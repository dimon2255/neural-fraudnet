"""Scoring one transaction at a time: what a service needs from a finished run.

Until now a model was only ever scored by the project's own scripts, on rows
the training code had prepared. A service gets something else: raw values,
one transaction or a few, from a caller who knows nothing about scalers or
logits. `Scorer` is the step between the two. It opens the folder of a run
that has been trained, scored and evaluated, and turns raw transactions into
scores, probabilities and decisions.

It does that with the code the run was trained and measured with, and with
no second version of any step:

    raw values -> build_features -> the scaler saved with the model -> the network
               -> the calibration chosen on validation -> the two decision rules

The usual way a served model goes wrong is by computing its inputs a little
differently from training. Nothing fails when that happens: the scores are
merely wrong. Sharing the code is what rules it out, and the tests hold it
by comparing the scores given here with the scores file the evaluation read.

This module needs NumPy alone. The web layer that calls it is `serve.py`.
See docs/adr/006.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import score_engine
from .data.creditcard import Transactions, sha256_of
from .data.preprocess import Standardizer, build_features, feature_names
from .evaluation.calibration import probability
from .evaluation.cost import expected_cost_rule
from .evaluation.report import Choices
from .explain import occlusion_contributions
from .scoring import EVALUATION_FILE, SCORING_SCRIPTS, Predict, model_file, read_summary

__all__ = ["COMPONENTS", "Scored", "Scorer"]

# The file's V1 to V28.
COMPONENTS = 28

# How far below the cut a score may fall and still count as reaching it,
# relative to the size of the cut. See `Scorer.score`.
_CUT_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Scored:
    """What the model says about each transaction of one request. Row i is transaction i."""

    logits: np.ndarray  # (rows,) the network's raw scores
    # (rows,) the probability of fraud after the correction fitted on the validation part
    probabilities: np.ndarray
    # (rows,) True where the raw score reaches the single cut frozen on the validation part
    flagged_by_cut: np.ndarray
    # (rows,) True where letting the payment through is expected to cost more than stopping it
    flagged_by_expected_cost: np.ndarray
    # (rows, features) how far each feature pushed the raw score; None unless asked for
    contributions: np.ndarray | None = None

    @property
    def rows(self) -> int:
        return len(self.logits)


@dataclass(frozen=True)
class Scorer:
    """A model together with everything a decision needs, read from one run folder."""

    predict: Predict  # scaled features in, one logit per row out
    standardizer: Standardizer  # the scaler of the model's training rows
    choices: Choices  # the calibration, the cut and the two assumed prices
    features: tuple[str, ...]  # the names of the model's inputs, in order
    time_of_day: bool  # whether the model was trained with the time-of-day features
    model: dict  # which model this is: its file, SHA-256 and implementation
    validation: dict  # the measurements `evaluation.json` holds for the validation part

    @classmethod
    def from_run(cls, run_dir: Path) -> Scorer:
        """Open a run that has been trained, scored and evaluated.

        A run is served with the choices that were made for it on the
        validation part, so the folder must hold an `evaluation.json` written
        for exactly the model that is in it now. The dataset is not needed:
        everything the scaler knows about the training rows was saved with
        the model.
        """
        summary = read_summary(run_dir)
        if "implementation" not in summary:
            raise SystemExit(
                f"{run_dir} was written by an earlier version of the training script, which did "
                "not record what kind of run it is. Train the run again."
            )
        kind = summary["implementation"]["name"]
        if kind != "engine":
            raise SystemExit(
                f"{run_dir} holds a run of kind {kind!r}. Only a network trained by "
                "`python -m fraudnet.train_engine` is served: it runs with NumPy alone."
            )
        model_path = model_file(run_dir, summary)
        # Taken before the file is opened. It is what ties the model to its evaluation.
        model_sha256 = sha256_of(model_path)

        path = run_dir / EVALUATION_FILE
        if not path.exists():
            raise SystemExit(
                f"{path} not found. A model is served with the calibration and the cut chosen "
                "for it on the validation part. Score that part and evaluate it first: "
                f"`python -m fraudnet.{SCORING_SCRIPTS[kind]} --run-dir {run_dir}`, then "
                f"`python -m fraudnet.evaluate {run_dir}`. If `evaluate` refuses because the "
                "test part of this model has already been scored, its choices are frozen: serve "
                "the folder that holds its evaluation instead."
            )
        evaluation = json.loads(path.read_text(encoding="utf-8"))
        if evaluation["model"]["sha256"] != model_sha256:
            raise SystemExit(
                f"{path} was written for another model than the one in the folder now: the "
                "model has been trained again since. Its calibration and cut do not belong to "
                "this model. Score and evaluate the validation part again first."
            )

        time_of_day = bool(summary["settings"]["time_of_day"])
        features = tuple(summary["features"])
        if features != feature_names(time_of_day):
            # The model would be given other inputs than the ones it was trained on.
            raise SystemExit(
                f"{run_dir} was trained on the features {list(features)}, but this code now "
                f"builds {list(feature_names(time_of_day))}. Train the run again."
            )

        predict, standardizer = score_engine.load(model_path, summary)
        return cls(
            predict=predict,
            standardizer=standardizer,
            choices=Choices.from_json(evaluation["choices"]),
            features=features,
            time_of_day=time_of_day,
            model=evaluation["model"],
            validation=evaluation["validation"],
        )

    def _logits(self, x: np.ndarray) -> np.ndarray:
        """One logit per row of scaled features, as a flat array of shape (rows,)."""
        return np.asarray(self.predict(x), dtype=np.float64).reshape(-1)

    def score(self, components, amount, seconds=None, *, explain: bool = False) -> Scored:
        """Score raw transactions: the file's V1 to V28, the amount, and the time if needed.

        `components` has shape (rows, 28) and `amount` shape (rows,).
        `seconds` is the file's time column, seconds since its first
        transaction. Only a model trained with the time-of-day features
        reads it, and such a model refuses to score without it.

        Each row is scored from its own values and the numbers saved with the
        model. Nothing is computed across the rows of a request, so a
        transaction gets the same score alone as among others, to within
        rounding.

        `explain` adds how far each feature pushed each raw score (exercise 9).

        Raises ValueError for input the model cannot score.
        """
        components = np.asarray(components, dtype=np.float64)
        amount = np.asarray(amount, dtype=np.float64).reshape(-1)
        if components.ndim != 2 or components.shape[1] != COMPONENTS:
            raise ValueError(
                f"each transaction needs {COMPONENTS} components; got shape {components.shape}"
            )
        rows = len(components)
        if rows == 0:
            raise ValueError("there is no transaction to score")
        if len(amount) != rows:
            raise ValueError(f"{rows} transactions but {len(amount)} amounts")
        if not np.isfinite(components).all():
            raise ValueError("every component must be a finite number")
        if not (np.isfinite(amount) & (amount >= 0)).all():
            raise ValueError("every amount must be a finite number that is not negative")

        if self.time_of_day:
            if seconds is None:
                raise ValueError(
                    "this model was trained with the time of day and needs `seconds` "
                    "for every transaction"
                )
            seconds = np.asarray(seconds, dtype=np.float64).reshape(-1)
            if len(seconds) != rows:
                raise ValueError(f"{rows} transactions but {len(seconds)} times")
            if not (np.isfinite(seconds) & (seconds >= 0)).all():
                raise ValueError("every time must be a finite number that is not negative")
        else:
            # The model has no input made from the time, so whatever was sent is not read.
            seconds = np.zeros(rows)

        transactions = Transactions(
            seconds=seconds,
            components=components,
            amount=amount,
            # Not known: that is what is being asked. `build_features` does not read it.
            is_fraud=np.full(rows, np.nan),
        )
        # The same two steps, in the same order, as `data.pipeline.prepare`. The
        # scaler is the one fitted on the training rows; it is never fitted here.
        x = self.standardizer.transform(build_features(transactions, time_of_day=self.time_of_day))

        # Finite inputs can still be too large for the arithmetic of the network.
        with np.errstate(over="ignore", invalid="ignore"):
            logits = self._logits(x)
        if not np.isfinite(logits).all():
            raise ValueError("a transaction's values are too large for the model to score")

        # The same rules as `evaluation.report.measure`, so that the decisions
        # made here are the ones that were measured.
        probabilities = probability(self.choices.calibration(logits))
        flagged_by_expected_cost = expected_cost_rule(probabilities, amount, self.choices.costs)
        # The single cut needs one allowance. The cut is the very score one
        # validation row had when the evaluation was made, and that row was
        # counted as flagged. Scored again, alone or in a batch of another
        # size, the same row can come out lower by one unit in the sixteenth
        # digit, because a matrix product rounds differently with the number
        # of rows it is given. A plain `>=` would then let the row through
        # when it is sent alone and flag it among others. A score within a
        # billionth of the cut therefore counts as reaching it. Rounding moves
        # a score by about 1e-16, ten million times less than that.
        allowance = _CUT_TOLERANCE * max(1.0, abs(self.choices.cut))
        flagged_by_cut = logits >= self.choices.cut - allowance

        contributions = None
        if explain:
            contributions = np.stack([occlusion_contributions(self._logits, row) for row in x])
            if contributions.shape != x.shape:
                raise ValueError(
                    f"expected one contribution per feature, shape {x.shape}; "
                    f"got {contributions.shape}"
                )
        return Scored(
            logits=logits,
            probabilities=probabilities,
            flagged_by_cut=flagged_by_cut,
            flagged_by_expected_cost=flagged_by_expected_cost,
            contributions=contributions,
        )
