"""The choices made on the validation part, and the measurements of any part.

Two functions, kept apart on purpose:

- `choose` looks at validation scores and fixes what has to be fixed before a
  decision can be made: the calibration and the cut. It refuses any other part.
- `measure` takes scores and choices and reports. It chooses nothing, so it
  can be pointed at the test part without the test part shaping anything.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..metrics import average_precision, count_outcomes, roc_auc
from .bootstrap import bootstrap_interval
from .calibration import PlattScaling, log_loss, probability, reliability_table
from .cost import Costs, cheapest_cut, cost_of, expected_cost_rule
from .curves import precision_recall_curve
from .scores import Scores

__all__ = ["Choices", "choose", "measure"]


@dataclass(frozen=True)
class Choices:
    """What is fixed on the validation part and then applied, unchanged, to the test part."""

    calibration: PlattScaling
    cut: float  # a logit: the cheapest single cut flags every row with `logit >= cut`
    costs: Costs

    def to_json(self) -> dict:
        return {
            "calibration": asdict(self.calibration),
            "cut": {"logit": self.cut, "probability": float(probability(self.cut))},
            "costs": asdict(self.costs),
        }

    @classmethod
    def from_json(cls, saved: dict) -> Choices:
        return cls(
            calibration=PlattScaling(**saved["calibration"]),
            cut=float(saved["cut"]["logit"]),
            costs=Costs(**saved["costs"]),
        )


def choose(validation: Scores, costs: Costs) -> Choices:
    """Fit the calibration and find the cheapest cut, on the validation part.

    Only the validation part may be given. A cut or a calibration fitted on
    the test part would make the test measurement a measurement of how well
    they were fitted to it.
    """
    if validation.part != "validation":
        raise ValueError(f"choices are made on the validation part, not on {validation.part!r}")
    cut, _ = cheapest_cut(validation.labels, validation.logits, validation.amounts, costs)
    return Choices(
        calibration=PlattScaling.fit(validation.labels, validation.logits),
        cut=cut,
        costs=costs,
    )


def _or_none(value: float) -> float | None:
    """JSON has no NaN, so a number that is undefined is written as null."""
    return None if np.isnan(value) else float(value)


def _calibration(labels: np.ndarray, logits: np.ndarray) -> dict:
    probabilities = probability(logits)
    return {
        # If the probabilities are honest, they add up to about the number of frauds.
        "expected_frauds": float(probabilities.sum()),
        "log_loss": log_loss(labels, logits),
        "bands": [
            {
                "low": band.low,
                "high": band.high,
                "rows": band.rows,
                "frauds": band.frauds,
                "mean_probability": _or_none(band.mean_probability),
                "fraud_rate": _or_none(band.fraud_rate),
            }
            for band in reliability_table(labels, probabilities)
        ],
    }


def _decision(scores: Scores, flagged: np.ndarray, costs: Costs) -> dict:
    counts = count_outcomes(scores.labels, flagged)
    return {
        **asdict(counts),
        "precision": _or_none(counts.precision),
        "recall": counts.recall,
        "cost": cost_of(scores.labels, scores.amounts, flagged, costs),
    }


def measure(
    scores: Scores,
    choices: Choices,
    *,
    with_roc_auc: bool = False,
    bootstrap: int = 0,
    seed: int = 0,
    baseline: Scores | None = None,
) -> dict:
    """Everything the evaluation reports about one model on one part of the data.

    Nothing is fitted here. The calibration and the cut come from `choices`.

    `with_roc_auc` adds the area under the ROC curve (exercise 7).
    `bootstrap` is a number of resamples: when it is not zero, average
    precision gets an interval from that many (exercise 8), drawn with `seed`.
    `baseline` holds another model's scores on the same rows; the result then
    includes the difference in average precision between the two, with an
    interval of its own when `bootstrap` is on.

    The result holds plain numbers and lists, ready to be written as JSON.
    """
    labels, logits, costs = scores.labels, scores.logits, choices.costs
    corrected = choices.calibration(logits)
    curve = precision_recall_curve(labels, logits).at_each_fraud()

    result = {
        "rows": scores.rows,
        "frauds": scores.frauds,
        "fraud_rate": scores.frauds / scores.rows,
        "fraud_amount": float(scores.amounts[labels == 1.0].sum()),
        "average_precision": average_precision(labels, logits),
        # One point for each cut that catches a fraud the cut before it missed.
        # Frauds with the same score share a point.
        "precision_recall": {
            "logit": curve.thresholds.tolist(),
            "flagged": curve.flagged.tolist(),
            "frauds_caught": curve.true_positives.tolist(),
            "precision": curve.precision.tolist(),
            "recall": curve.recall.tolist(),
        },
        "calibration": {
            "as_scored": _calibration(labels, logits),
            "corrected": _calibration(labels, corrected),
        },
        "decisions": {
            "flag_nothing": _decision(scores, np.zeros(scores.rows, dtype=bool), costs),
            # A logit of 0 is a probability of 0.5, as the model gave it.
            "probability_0.5": _decision(scores, logits >= 0.0, costs),
            "cheapest_cut": _decision(scores, logits >= choices.cut, costs),
            "expected_cost_rule": _decision(
                scores, expected_cost_rule(probability(corrected), scores.amounts, costs), costs
            ),
        },
    }

    if with_roc_auc:
        result["roc_auc"] = float(roc_auc(labels, logits))

    # One generator for the whole report, used in a fixed order: first the
    # interval of the model's own score, then the interval of the difference.
    rng = np.random.default_rng(seed)
    if bootstrap:
        low, high = bootstrap_interval(
            lambda chosen: average_precision(labels[chosen], logits[chosen]),
            scores.rows,
            rounds=bootstrap,
            rng=rng,
        )
        result["average_precision_interval"] = [float(low), float(high)]

    if baseline is not None:
        if not scores.same_rows_as(baseline):
            raise ValueError("the baseline was not scored on the same rows as this model")
        other = baseline.logits
        comparison = {
            "model_sha256": baseline.model_sha256,
            "average_precision": average_precision(labels, other),
            "difference": average_precision(labels, logits) - average_precision(labels, other),
        }
        if bootstrap:
            # The same sample of rows for both models: what is resampled is the difference.
            low, high = bootstrap_interval(
                lambda chosen: (
                    average_precision(labels[chosen], logits[chosen])
                    - average_precision(labels[chosen], other[chosen])
                ),
                scores.rows,
                rounds=bootstrap,
                rng=rng,
            )
            comparison["difference_interval"] = [float(low), float(high)]
        result["against_baseline"] = comparison

    return result
