"""Watch the network learn: train one epoch at a time, and ask the API after each.

    python examples/watch_it_learn.py                # 20 epochs on the real data
    python examples/watch_it_learn.py --epochs 5     # fewer

Needs the dataset (`python -m fraudnet.data.creditcard`) and the API's
libraries (`pip install -e ".[api]"`). Run it from the repository root.

The loop in `main` is the whole project on one screen. Each turn of it does
what the five milestones built, in the order they were built:

    train_one_epoch     one pass over the training rows, on the from-scratch engine
    save                the weights and the scaler, the way `train_engine` saves a run
    score_engine        one score for every validation row
    evaluate            the calibration and the cheapest cut, chosen on those scores
    the API             a raw transaction in, a probability and two decisions out

So every epoch leaves a folder under `runs/watch/` that holds a complete run:
the network as it was after that epoch, with a calibration and a cut of its
own. Any of them can be served afterwards, for example
`python -m fraudnet.serve --run-dir runs/watch/epoch-01`.

Three transactions are watched. They are rows of the validation part, picked
by rules that need no model (see `choose_watched`), and each is sent to the
API on its own, as a caller with one payment would send it. The API is asked
inside this process, through FastAPI's test client: the same checks, the same
handlers and the same JSON as over HTTP, with no port opened.

Only the training and validation parts are used. The test part is split off
and never read.

The loop is the loop of `train_engine`: with the same flags it arrives at the
same model file, byte for byte. So on a machine where the test part of such a
model has been scored, the project refuses to choose a calibration and a cut
for that model again, and this script stops at that epoch with the project's
own message. That refusal is right. Use another `--seed`.

This file is an example and not part of the package: it imports the web layer,
which nothing inside `fraudnet` may do (see docs/adr/006 and docs/adr/007).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fraudnet import score_engine
from fraudnet.data.creditcard import Transactions, load_transactions
from fraudnet.data.pipeline import TEST_FROM, VALIDATION_FROM, PreparedData, prepare
from fraudnet.data.split import split_by_time
from fraudnet.engine import MLP, Adam, Module
from fraudnet.evaluate import evaluate_validation
from fraudnet.evaluation.cost import Costs
from fraudnet.metrics import confusion_counts
from fraudnet.runs import (
    add_shared_arguments,
    print_data,
    remove_summary,
    resolve_pos_weight,
    summarise,
    write_summary,
)
from fraudnet.serving import Scorer
from fraudnet.train_engine import save_model
from fraudnet.training import EpochResult, evaluate, predict_logits, train_one_epoch

try:
    from fastapi.testclient import TestClient

    from fraudnet.serve import create_app
except (ImportError, RuntimeError) as error:
    # FastAPI is missing (ImportError), or the library its test client runs on is
    # (Starlette raises RuntimeError for that).
    raise SystemExit(
        'This example asks the scoring API. Install its libraries first: pip install -e ".[api]"'
    ) from error


@dataclass(frozen=True)
class Watched:
    """One transaction that is sent to the API after every epoch."""

    name: str  # what it is, for the table
    amount: float
    is_fraud: bool
    sent: dict  # the transaction as the JSON a caller sends: raw values, nothing scaled


@dataclass(frozen=True)
class Epoch:
    """What one turn of the loop produced."""

    result: EpochResult  # the epoch's measurements, as `fit` reports them
    run_dir: Path  # the folder that holds this epoch's model, scores and evaluation
    answers: list[dict]  # the API's whole answer about each watched transaction, in order


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_shared_arguments(parser, run_dir=Path("runs") / "watch")
    args = parser.parse_args(argv)
    if args.patience is not None:
        parser.error("--patience has no use here: every epoch is kept and shown")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def choose_watched(transactions: Transactions, time_of_day: bool = False) -> list[Watched]:
    """Three validation transactions, picked by their amounts alone.

    - the smallest fraud of the validation part,
    - its largest fraud,
    - its largest genuine payment.

    Where several rows share an amount, the first in the file's order is
    taken. No model is needed to apply these rules, so the same three rows are
    watched whatever is trained. Which rules to use was decided after looking
    at the validation part, as every choice in this project is: see the
    milestone 6 progress record for the first pick and why it was dropped.
    """
    rows = split_by_time(transactions.seconds, VALIDATION_FROM, TEST_FROM).validation
    is_fraud = transactions.is_fraud[rows] == 1
    frauds, genuine = rows[is_fraud], rows[~is_fraud]
    if len(frauds) == 0 or len(genuine) == 0:
        raise SystemExit("The validation part needs a fraud and a genuine payment to watch.")

    # `argmin` and `argmax` return the first of several equal values.
    picked = [
        ("smallest fraud", frauds[np.argmin(transactions.amount[frauds])]),
        ("largest fraud", frauds[np.argmax(transactions.amount[frauds])]),
        ("largest genuine", genuine[np.argmax(transactions.amount[genuine])]),
    ]
    watched = []
    for name, row in picked:
        sent = {
            "components": transactions.components[row].tolist(),
            "amount": float(transactions.amount[row]),
        }
        if time_of_day:  # only a model trained with the time of day reads it
            sent["seconds"] = float(transactions.seconds[row])
        watched.append(
            Watched(
                name=name,
                amount=float(transactions.amount[row]),
                is_fraud=bool(transactions.is_fraud[row] == 1),
                sent=sent,
            )
        )
    return watched


def save_as_run(
    run_dir: Path,
    args: argparse.Namespace,
    data: PreparedData,
    model: Module,
    pos_weight: float,
    history: list[EpochResult],
) -> None:
    """Write the model as it is now the way `train_engine` writes a finished run.

    The summary says what would train this very model again: the same settings
    with `--epochs` set to the number of epochs run so far.
    """
    kept = history[-1]
    validation = data.validation
    at_half = confusion_counts(validation.y, predict_logits(model, validation.x), threshold=0.0)
    settings = argparse.Namespace(**{**vars(args), "epochs": kept.epoch, "run_dir": run_dir})
    summary = summarise(
        settings,
        data,
        pos_weight,
        history,
        kept,
        at_half,
        implementation={"name": "engine", "precision": "float64"},
    )
    # The order `train_engine` keeps: no summary ever lies beside another model.
    remove_summary(run_dir)
    save_model(run_dir / "model.npz", model, data.standardizer)
    write_summary(run_dir, summary)


def ask_the_api(run_dir: Path, watched: Sequence[Watched]) -> list[dict]:
    """Open the run as the service does, and send it each watched transaction on its own."""
    client = TestClient(create_app(Scorer.from_run(run_dir)))
    answers = []
    for transaction in watched:
        response = client.post("/score", json={"transactions": [transaction.sent]})
        if response.status_code != 200:
            raise SystemExit(f"The API refused a request ({response.status_code}): {response.text}")
        answers.append(response.json())
    return answers


def _word(flagged: bool) -> str:
    return "flag" if flagged else "pass"


def print_watched(watched: Sequence[Watched]) -> None:
    print("watching three validation transactions, each sent to the API alone:")
    for transaction in watched:
        kind = "a fraud" if transaction.is_fraud else "genuine"
        print(f"  {transaction.name:<16} amount {transaction.amount:>10,.2f}  ({kind})")


def print_header(watched: Sequence[Watched]) -> None:
    print(f"{'':>25}" + "".join(f" | {transaction.name:<21}" for transaction in watched))
    print("epoch  train loss  val AP" + " | probability cut  rule" * len(watched))


def print_epoch(epoch: Epoch) -> None:
    result = epoch.result
    line = (
        f"{result.epoch:>5}  {result.train_loss:>10.5f}  "
        f"{result.validation_average_precision:>6.4f}"
    )
    for answer in epoch.answers:
        about = answer["results"][0]
        flagged = about["flagged"]
        line += (
            f" | {about['probability']:>11.5f} {_word(flagged['cheapest_cut'])} "
            f"{_word(flagged['expected_cost_rule'])}"
        )
    print(line)


def main(argv: Sequence[str] | None = None) -> list[Epoch]:
    args = parse_args(argv)
    if not args.data.exists():
        raise SystemExit(
            f"{args.data} not found. Run `python -m fraudnet.data.creditcard` to download it."
        )
    started = time.perf_counter()
    # The raw rows are kept beside the prepared ones: the API is sent raw values.
    transactions = load_transactions(args.data)
    data = prepare(transactions, time_of_day=args.time_of_day)
    watched = choose_watched(transactions, args.time_of_day)
    train, validation = data.train, data.validation
    pos_weight = resolve_pos_weight(args.pos_weight, train.y)
    # The two assumed prices. Every epoch is evaluated with them, and the last
    # lines printed name them.
    costs = Costs()

    print_data(data)
    print(f"seed {args.seed}, hidden layers {list(args.hidden)}")
    print_watched(watched)
    print_header(watched)

    # The same start as `train_engine`: one generator, the starting weights
    # drawn first and every epoch's shuffle after them.
    rng = np.random.default_rng(args.seed)
    model = MLP(in_features=train.x.shape[1], hidden_sizes=args.hidden, rng=rng)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    epochs: list[Epoch] = []
    history: list[EpochResult] = []
    for number in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()

        # 1. Learn: one pass over the training rows, a batch at a time.
        train_loss = train_one_epoch(
            model, optimizer, train.x, train.y, args.batch_size, rng, pos_weight
        )
        validation_loss, validation_ap = evaluate(model, validation.x, validation.y)
        history.append(
            EpochResult(
                epoch=number,
                train_loss=train_loss,
                validation_loss=validation_loss,
                validation_average_precision=validation_ap,
                seconds=time.perf_counter() - epoch_started,
            )
        )

        # 2. Save the network as it is now, as a run of its own.
        run_dir = args.run_dir / f"epoch-{number:02d}"
        save_as_run(run_dir, args, data, model, pos_weight, history)

        # 3. Score every validation row with it. The script prints a line for
        #    each file it writes, which the table has no room for.
        with contextlib.redirect_stdout(io.StringIO()):
            score_engine.main(["--run-dir", str(run_dir)], data=data)

        # 4. Choose this epoch's calibration and cut on those scores.
        evaluate_validation(run_dir, costs)

        # 5. Serve it, and ask.
        epoch = Epoch(result=history[-1], run_dir=run_dir, answers=ask_the_api(run_dir, watched))
        epochs.append(epoch)
        print_epoch(epoch)

    print(
        f"{len(epochs)} epochs in {time.perf_counter() - started:.1f} seconds; "
        f"each one is a run that can be served, under {args.run_dir}"
    )
    print("cut: the single cut chosen on validation. rule: the expected-cost rule, which rests")
    print(
        f"on two assumed prices ({costs.false_alarm:g} for a false alarm, the amount plus "
        f"{costs.missed_fraud_fee:g} for a missed fraud)."
    )
    for epoch in (epochs[0], epochs[-1]) if len(epochs) > 1 else epochs:
        print(f"\nthe API's answer about the {watched[0].name} after epoch {epoch.result.epoch}:")
        print(json.dumps(epoch.answers[0], indent=2))
    return epochs


if __name__ == "__main__":
    main()
