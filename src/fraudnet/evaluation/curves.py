"""The precision-recall curve: every cut a ranking allows, and what each one gives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import as_vectors

__all__ = ["PrecisionRecallCurve", "precision_recall_curve"]


@dataclass(frozen=True)
class PrecisionRecallCurve:
    """One point per possible cut, from the strictest cut to the loosest.

    Point i is what flagging every row with `score >= thresholds[i]` gives.
    The first point flags only the highest-scored rows and the last point
    flags everything.
    """

    thresholds: np.ndarray  # falling: each distinct score, from the highest
    flagged: np.ndarray  # rows flagged at that cut
    true_positives: np.ndarray  # frauds among them
    precision: np.ndarray  # true_positives / flagged
    recall: np.ndarray  # true_positives / all frauds

    def __len__(self) -> int:
        return len(self.thresholds)

    def at_each_fraud(self) -> PrecisionRecallCurve:
        """Only the points where the cut catches a fraud it did not catch before.

        Between two such points a looser cut adds false alarms and nothing
        else, so these are the cuts worth considering, and there are at most
        as many of them as there are frauds.
        """
        caught_more = np.diff(self.true_positives, prepend=0) > 0
        return PrecisionRecallCurve(
            thresholds=self.thresholds[caught_more],
            flagged=self.flagged[caught_more],
            true_positives=self.true_positives[caught_more],
            precision=self.precision[caught_more],
            recall=self.recall[caught_more],
        )


def precision_recall_curve(labels, scores) -> PrecisionRecallCurve:
    """Precision and recall at every cut the scores allow.

    A model gives each transaction a score, and a decision needs a cut: flag
    everything at or above it. Moving the cut down flags more rows. Recall
    (the share of frauds caught) can only rise, and precision (the share of
    flagged rows that are fraud) mostly falls. The curve is the whole list of
    those trades, and choosing a cut means choosing a point on it.

    Rows with the same score cannot be told apart by a cut, so there is one
    point per distinct score. `fraudnet.metrics.average_precision` is the
    area under this curve.
    """
    y, s = as_vectors(labels, scores)
    positives = y.sum()
    if positives == 0:
        raise ValueError("the precision-recall curve is undefined when no label is positive")

    order = np.argsort(-s, kind="stable")
    y_sorted, s_sorted = y[order], s[order]
    # The last row of each run of equal scores: the only places a cut can sit.
    last_of_run = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
    true_positives = np.cumsum(y_sorted)[last_of_run]
    flagged = last_of_run + 1

    return PrecisionRecallCurve(
        thresholds=s_sorted[last_of_run],
        flagged=flagged,
        true_positives=true_positives.astype(np.int64),
        precision=true_positives / flagged,
        recall=true_positives / positives,
    )
