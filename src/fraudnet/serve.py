"""Serve a trained network over HTTP: raw transactions in, scores and decisions out.

    python -m fraudnet.serve                           # serves runs/engine on http://127.0.0.1:8000
    python -m fraudnet.serve --run-dir runs/linear     # another run
    python -m fraudnet.serve --explain --drift         # with the two exercise switches on

The run must have been trained by `train_engine`, scored and evaluated: the
service answers with the calibration and the cut that `evaluate` chose for
the model on the validation part. Once it is running, http://127.0.0.1:8000/docs
describes every address and lets you try them from a browser.

    GET  /health    is the service up, and which model does it hold
    GET  /model     what the model is: its inputs, its choices, its validation figures
    POST /score     score between 1 and 1,000 transactions
    GET  /drift     how the probabilities given out compare with validation (--drift)

This file is the web layer and nothing else. It checks what comes in, hands
arrays to `serving.Scorer`, and shapes what goes out. It is the only file in
the project that imports FastAPI, and nothing imports it; the scoring itself
is in `serving.py` and needs NumPy alone. See docs/adr/006.

The service is a demonstration. It has no login and listens on this machine
only unless `--host` says otherwise.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .monitoring import ScoreMonitor
from .serving import COMPONENTS, Scorer

__all__ = ["MAX_TRANSACTIONS", "create_app", "main", "parse_args"]

# The most transactions one request may hold. It bounds the work, and the
# memory, that a single call can ask for.
MAX_TRANSACTIONS = 1000

_COSTS_NOTE = (
    "The two costs are assumptions, not measurements: a fixed cost for flagging a genuine "
    "transaction, and the amount plus a fixed fee for a fraud that is not flagged."
)


class _Checked(BaseModel):
    """What every request model has in common.

    `extra="forbid"` refuses a field the API does not know. Without it a
    misspelt name would be dropped in silence. `strict=True` refuses a value
    of the wrong kind instead of converting it: the text "12.5" and the value
    `true` are not amounts.
    """

    model_config = ConfigDict(extra="forbid", strict=True)


# JSON has no way to write not-a-number or infinity, but Python's reader
# accepts the words NaN and Infinity all the same. They are refused here.
_Finite = Annotated[float, Field(allow_inf_nan=False)]
_FiniteNotNegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class TransactionIn(_Checked):
    """One transaction, as the dataset's file describes it."""

    components: Annotated[
        list[_Finite],
        Field(
            min_length=COMPONENTS,
            max_length=COMPONENTS,
            description="The file's V1 to V28, in that order.",
        ),
    ]
    amount: Annotated[_FiniteNotNegative, Field(description="The amount, in the file's currency.")]
    seconds: Annotated[
        _FiniteNotNegative | None,
        Field(
            description=(
                "The file's Time column: seconds since its first transaction. Needed only by "
                "a model trained with the time-of-day features; `GET /model` says whether "
                "this one was."
            )
        ),
    ] = None


class ScoreRequest(_Checked):
    transactions: Annotated[list[TransactionIn], Field(min_length=1, max_length=MAX_TRANSACTIONS)]
    explain: Annotated[
        bool,
        Field(description="Also say how far each feature pushed each score. Needs `--explain`."),
    ] = False


class Flagged(BaseModel):
    """The two decisions that milestone 4 measured. The API gives both and picks neither."""

    cheapest_cut: Annotated[
        bool, Field(description="The raw score reaches the single cut frozen on validation.")
    ]
    expected_cost_rule: Annotated[
        bool,
        Field(
            description=(
                "Letting the payment through is expected to cost more than stopping it: "
                "probability * (amount + fee) > (1 - probability) * false-alarm cost."
            )
        ),
    ]


class Contribution(BaseModel):
    feature: str
    contribution: Annotated[
        float,
        Field(
            description=(
                "The raw score, minus the raw score with this feature set to its training "
                "average. Positive means it pushed towards fraud."
            )
        ),
    ]


class Result(BaseModel):
    logit: Annotated[float, Field(description="The network's raw score.")]
    probability: Annotated[
        float,
        Field(description="The probability of fraud, after the correction fitted on validation."),
    ]
    flagged: Flagged
    contributions: Annotated[
        list[Contribution] | None,
        Field(description="Every feature, the one that pushed hardest towards fraud first."),
    ] = None


class ScoreResponse(BaseModel):
    model_sha256: Annotated[str, Field(description="Names the model file that gave the scores.")]
    results: Annotated[list[Result], Field(description="One per transaction, in the order sent.")]


def create_app(
    scorer: Scorer, *, explain: bool = False, monitor: ScoreMonitor | None = None
) -> FastAPI:
    """The web application for one opened run.

    `explain` allows requests to ask for contributions (exercise 9).
    `monitor`, when given, counts the probabilities handed out and is read
    at `/drift` (exercise 10).
    """
    app = FastAPI(
        title="fraudnet",
        version=__version__,
        description=(
            "Scores card transactions in the format of the ULB credit card dataset with a "
            "network trained from scratch in NumPy. A demonstration: the dataset's 28 "
            "components cannot be computed for a new payment, so this cannot score a real one."
        ),
    )

    @app.exception_handler(RequestValidationError)
    async def refuse(request: Request, error: RequestValidationError) -> JSONResponse:
        """Say what is wrong with a request, without repeating the value that was sent.

        FastAPI's own answer includes the refused value. A value of NaN or
        infinity cannot be written as JSON, so that answer fails while it is
        being written, and the caller gets a 500 (a fault of the service)
        for what was a fault of the request. The tests found this.
        """
        detail = [
            {"type": fault["type"], "loc": list(fault["loc"]), "msg": fault["msg"]}
            for fault in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    # The handlers below are plain functions, not `async` ones. FastAPI then
    # runs each request on a worker thread, so a slow scoring call does not
    # hold up the others. It is also why `ScoreMonitor` needs its lock.

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_sha256": scorer.model["sha256"]}

    @app.get("/model")
    def model() -> dict:
        measured = scorer.validation
        return {
            "model": scorer.model,
            "features": list(scorer.features),
            "needs_seconds": scorer.time_of_day,
            "choices": scorer.choices.to_json(),
            "costs_note": _COSTS_NOTE,
            # Every figure here was measured on the validation part, the part
            # the choices above were made on. The model card has the rest.
            "validation": {
                "rows": measured["rows"],
                "frauds": measured["frauds"],
                "average_precision": measured["average_precision"],
                "decisions": {
                    name: measured["decisions"][name]
                    for name in ("flag_nothing", "cheapest_cut", "expected_cost_rule")
                },
            },
            "switches": {"explain": explain, "drift": monitor is not None},
        }

    @app.post("/score", response_model=ScoreResponse, response_model_exclude_none=True)
    def score(request: ScoreRequest) -> ScoreResponse:
        if request.explain and not explain:
            raise HTTPException(
                status_code=400,
                detail="This service was started without --explain and gives no contributions.",
            )
        sent = request.transactions
        seconds = None
        if scorer.time_of_day:
            if any(transaction.seconds is None for transaction in sent):
                raise HTTPException(
                    status_code=422,
                    detail=(
                        "This model was trained with the time of day: every transaction "
                        "needs `seconds`."
                    ),
                )
            seconds = [transaction.seconds for transaction in sent]

        try:
            scored = scorer.score(
                [transaction.components for transaction in sent],
                [transaction.amount for transaction in sent],
                seconds,
                explain=request.explain,
            )
        except NotImplementedError as error:  # the switch is on and exercise 9 is not written
            raise HTTPException(status_code=501, detail=str(error)) from error
        except ValueError as error:  # input that passed the checks above and still cannot be scored
            raise HTTPException(status_code=422, detail=str(error)) from error

        if monitor is not None:
            monitor.record(scored.probabilities)

        results = []
        for i in range(scored.rows):
            contributions = None
            if scored.contributions is not None:
                row = scored.contributions[i]
                # Largest first: what pushed hardest towards fraud leads the list.
                contributions = [
                    Contribution(feature=scorer.features[j], contribution=float(row[j]))
                    for j in np.argsort(-row, kind="stable")
                ]
            results.append(
                Result(
                    logit=float(scored.logits[i]),
                    probability=float(scored.probabilities[i]),
                    flagged=Flagged(
                        cheapest_cut=bool(scored.flagged_by_cut[i]),
                        expected_cost_rule=bool(scored.flagged_by_expected_cost[i]),
                    ),
                    contributions=contributions,
                )
            )
        return ScoreResponse(model_sha256=scorer.model["sha256"], results=results)

    @app.get("/drift")
    def drift() -> dict:
        if monitor is None:
            raise HTTPException(status_code=404, detail="This service was started without --drift.")
        try:
            return monitor.report()
        except NotImplementedError as error:  # the switch is on and exercise 10 is not written
            raise HTTPException(status_code=501, detail=str(error)) from error

    return app


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs") / "engine",
        help="the folder of a run that has been trained by train_engine, scored and evaluated",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="the address to listen on; the default is reachable from this machine only",
    )
    parser.add_argument("--port", type=int, default=8000, help="the port to listen on")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="let a request ask how far each feature pushed its score (exercise 9)",
    )
    parser.add_argument(
        "--drift",
        action="store_true",
        help="count the probabilities given out and compare them with validation (exercise 10)",
    )
    return parser.parse_args(argv)


def build_app(args: argparse.Namespace) -> FastAPI:
    """Open the run the flags name and build the application for it."""
    scorer = Scorer.from_run(args.run_dir)
    monitor = None
    if args.drift:
        try:
            monitor = ScoreMonitor.from_validation(scorer.validation)
        except ValueError as error:
            raise SystemExit(
                f"{args.run_dir}: --drift cannot be used with this run: {error}"
            ) from error
    return create_app(scorer, explain=args.explain, monitor=monitor)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    app = build_app(args)
    print(f"serving {args.run_dir} on http://{args.host}:{args.port} (see /docs)")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("No login is asked for: anyone who can reach this address can use the service.")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
