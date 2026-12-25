"""Measures of how well a model's scores pick out rare positives.

Accuracy says almost nothing when 998 of every 1,000 transactions are genuine:
a model that never flags anything is 99.8% accurate. The measures here look
only at how the positives (the frauds) are ranked and caught.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ConfusionCounts", "average_precision", "confusion_counts"]


def _as_vectors(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    """Flatten labels and scores to 1-D, so (N, 1) model output is accepted."""
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if y.size != s.size:
        raise ValueError(f"{y.size} labels but {s.size} scores")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0 or 1")
    if np.isnan(s).any():
        raise ValueError("scores contain NaN")
    return y, s


def average_precision(labels, scores) -> float:
    """Area under the precision-recall curve.

    Sort the rows from the highest score to the lowest and move a threshold
    down the list. At each position:

        precision = frauds flagged so far / rows flagged so far
        recall    = frauds flagged so far / all frauds

    Average precision adds up the precision at every step where recall rises,
    weighted by how much it rose:

        AP = sum over thresholds of (recall_k - recall_(k-1)) * precision_k

    A perfect ranking (every fraud above every genuine row) scores 1. A random
    ranking scores about the fraud rate. On data with 0.2% fraud, chance is
    therefore about 0.002, and a score of 0.5 is far better than chance.

    Rows with the same score cannot be ranked against each other, so a
    threshold only falls between distinct scores. Any score that orders the
    rows the same way gives the same result: logits and probabilities are
    interchangeable here.
    """
    y, s = _as_vectors(labels, scores)
    positives = y.sum()
    if positives == 0:
        raise ValueError("average precision is undefined when no label is positive")

    order = np.argsort(-s, kind="stable")
    y_sorted, s_sorted = y[order], s[order]
    # The last row of each run of equal scores: the only places a threshold can sit.
    last_of_run = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
    true_positives = np.cumsum(y_sorted)[last_of_run]
    flagged = last_of_run + 1

    precision = true_positives / flagged
    recall = true_positives / positives
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


@dataclass(frozen=True)
class ConfusionCounts:
    """The four outcomes of flagging every row whose score reaches a threshold."""

    true_positives: int  # frauds flagged
    false_positives: int  # genuine rows flagged (false alarms)
    false_negatives: int  # frauds missed
    true_negatives: int  # genuine rows left alone

    @property
    def precision(self) -> float:
        """Of the rows flagged, the share that were fraud. NaN when nothing was flagged."""
        flagged = self.true_positives + self.false_positives
        return self.true_positives / flagged if flagged else float("nan")

    @property
    def recall(self) -> float:
        """Of the frauds, the share that were flagged. NaN when there were no frauds."""
        positives = self.true_positives + self.false_negatives
        return self.true_positives / positives if positives else float("nan")


def confusion_counts(labels, scores, threshold: float) -> ConfusionCounts:
    """Count the outcomes of flagging every row with `score >= threshold`.

    The threshold is on the same scale as the scores: 0.0 for logits is the
    same cut as 0.5 for probabilities.
    """
    y, s = _as_vectors(labels, scores)
    flagged = s >= threshold
    fraud = y == 1.0
    return ConfusionCounts(
        true_positives=int(np.sum(flagged & fraud)),
        false_positives=int(np.sum(flagged & ~fraud)),
        false_negatives=int(np.sum(~flagged & fraud)),
        true_negatives=int(np.sum(~flagged & ~fraud)),
    )
