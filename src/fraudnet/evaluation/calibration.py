"""Calibration: can a model's probabilities be taken at their word?

A model is calibrated when, of all the transactions it gives a probability of
0.2, about one in five is a fraud. Ranking does not need that: any scores
that put the frauds on top rank equally well. A decision about money does. It
multiplies the probability by an amount, and a probability that is ten times
too large gives an expected loss that is ten times too large.

Training with plain cross-entropy pushes a network towards calibrated
probabilities on the rows it trains on. On later rows nothing guarantees it,
and a class weight in the loss (`--pos-weight`) breaks it on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import as_vectors

__all__ = ["BANDS", "Band", "PlattScaling", "log_loss", "probability", "reliability_table"]

# The cuts between the bands of the reliability table. They are unequal on
# purpose: with 0.2% fraud almost every row has a probability near zero, and
# equal bands would put nearly all of them in the first one.
BANDS = (0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0)


def probability(logits) -> np.ndarray:
    """Turn logits into probabilities: 1 / (1 + exp(-logit)).

    Written with `logaddexp` so that a large negative logit gives a small
    probability instead of an overflow warning.
    """
    logits = np.asarray(logits, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -logits))


def log_loss(labels, logits) -> float:
    """Mean cross-entropy: the loss the network was trained on, without a class weight.

    For one row it is -log(p) if the row is a fraud and -log(1 - p) if it is
    genuine, where p is the probability the model gave. A confident wrong
    answer is punished heavily: a fraud given p = 0.0001 costs 9.2, a fraud
    given p = 0.5 costs 0.69. It is the `validation loss` column of the
    training scripts, and it is computed from the logit for the reason given
    in `fraudnet.engine.losses`.
    """
    y, z = as_vectors(labels, logits)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


@dataclass(frozen=True)
class Band:
    """The rows whose probability falls in one band of the reliability table."""

    low: float
    high: float
    rows: int
    frauds: int
    mean_probability: float  # what the model said, on average; NaN for an empty band

    @property
    def fraud_rate(self) -> float:
        """What happened: the share of the band's rows that were fraud. NaN for an empty band."""
        return self.frauds / self.rows if self.rows else float("nan")


def reliability_table(labels, probabilities, edges=BANDS) -> list[Band]:
    """Sort the rows into bands of probability and compare each band with what happened.

    In a calibrated model each band's mean probability is close to its fraud
    rate. A band holds the rows with `low <= probability < high`; the last
    band also holds a probability of exactly 1.

    With few frauds the comparison is rough. A band with 20 rows and 6 frauds
    has a fraud rate of 0.30, and one fraud more or less moves it by 0.05.
    """
    y, p = as_vectors(labels, probabilities)
    edges = np.asarray(edges, dtype=np.float64)
    if edges[0] != 0.0 or edges[-1] != 1.0 or np.any(np.diff(edges) <= 0):
        raise ValueError("the band edges must rise from 0 to 1")
    if p.min(initial=0.0) < 0.0 or p.max(initial=0.0) > 1.0:
        raise ValueError("probabilities must lie between 0 and 1")

    # The band of each row: how many of the inner edges its probability has reached.
    band = np.searchsorted(edges[1:-1], p, side="right")
    table = []
    for i in range(len(edges) - 1):
        inside = band == i
        rows = int(inside.sum())
        table.append(
            Band(
                low=float(edges[i]),
                high=float(edges[i + 1]),
                rows=rows,
                frauds=int(y[inside].sum()),
                mean_probability=float(p[inside].mean()) if rows else float("nan"),
            )
        )
    return table


@dataclass(frozen=True)
class PlattScaling:
    """A correction of two numbers: corrected logit = slope * logit + intercept.

    The intercept moves every probability up or down together, which repairs
    a model that sees fraud everywhere or nowhere. The slope stretches or
    squeezes the scores around that point: a slope below 1 pulls overconfident
    probabilities back towards the middle. A slope of 1 and an intercept of 0
    change nothing.

    The slope comes out positive when frauds score higher on average than
    genuine rows, as they do for any useful model. The correction then leaves
    the order of the rows as it was, so average precision is the same before
    and after. Only the probabilities change.

    It is named after John Platt, who used it to turn the scores of support
    vector machines into probabilities.
    """

    slope: float
    intercept: float

    def __call__(self, logits) -> np.ndarray:
        """Correct logits. The result is again a logit; `probability` turns it into one."""
        return self.slope * np.asarray(logits, dtype=np.float64) + self.intercept

    @classmethod
    def fit(cls, labels, logits, iterations: int = 100) -> PlattScaling:
        """Find the slope and intercept that give the lowest `log_loss` on these rows.

        This is a logistic regression with a single input, the logit, and it
        must be fitted on rows the model was not trained on: on its training
        rows a network looks more certain than it has reason to be.

        The loss is bowl-shaped in the two numbers, so Newton's method finds
        the bottom in a few steps. Each step treats the bowl as a parabola,
        using the slope of the loss (the gradient) and its curvature (the
        Hessian), and jumps to that parabola's lowest point. Far from the
        bottom the parabola can be a poor fit and the jump can overshoot, so
        a step that fails to lower the loss is halved until it does.

        Two precautions make that work on any scores, including a tree
        model's, which can be logits of plus and minus 40. The search starts
        from the correction that ignores the score and gives every row the
        fraud rate, where the bowl is well rounded. Starting from "change
        nothing" fails on such scores: every probability is then 0 or 1 to
        many digits, and the bowl is flat there. And the logits are shifted
        and scaled to mean 0 and spread 1 while fitting, as the network's
        inputs are, and the two numbers are converted back at the end.
        """
        y, z = as_vectors(labels, logits)
        if y.min() == y.max():
            raise ValueError("fitting needs both frauds and genuine rows")

        rate = y.mean()
        intercept = float(np.log(rate / (1.0 - rate)))  # every row gets the fraud rate
        if z.max() == z.min():
            return cls(slope=0.0, intercept=intercept)  # one score for all rows: nothing to scale
        centre, spread = z.mean(), z.std()
        u = (z - centre) / spread

        def loss(slope: float, intercept: float) -> float:
            corrected = slope * u + intercept
            return float(np.mean(np.logaddexp(0.0, corrected) - y * corrected))

        slope = 0.0
        current = loss(slope, intercept)
        for _ in range(iterations):
            p = probability(slope * u + intercept)
            error = p - y
            gradient = np.array([np.mean(error * u), np.mean(error)])
            weight = p * (1.0 - p)
            hessian = np.array(
                [
                    [np.mean(weight * u * u), np.mean(weight * u)],
                    [np.mean(weight * u), np.mean(weight)],
                ]
            )
            # Least squares instead of a plain solve: it still answers when
            # the curvature has shrunk to nothing, as it does once the scores
            # separate the two classes perfectly.
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]

            size = 1.0
            for _ in range(60):
                candidate = (slope - size * step[0], intercept - size * step[1])
                candidate_loss = loss(*candidate)
                if candidate_loss <= current:
                    break
                size /= 2.0
            else:
                break  # no step in this direction lowers the loss: this is the bottom

            moved = size * float(np.abs(step).max())
            (slope, intercept), current = candidate, candidate_loss
            if moved < 1e-12:
                break
        # Back from the scaled logit to the logit itself:
        # slope * (z - centre) / spread + intercept.
        return cls(
            slope=float(slope / spread), intercept=float(intercept - slope * centre / spread)
        )
