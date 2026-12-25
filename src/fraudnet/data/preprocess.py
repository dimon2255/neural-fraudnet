"""Turning the file's columns into the numbers the network is given."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .creditcard import Transactions

__all__ = [
    "SECONDS_PER_DAY",
    "Standardizer",
    "build_features",
    "feature_names",
    "time_of_day_features",
]

SECONDS_PER_DAY = 86_400


def time_of_day_features(seconds: np.ndarray) -> np.ndarray:
    """Where each transaction falls in the 24-hour cycle, as two columns.

    The raw time column counts seconds from the first transaction. That is no
    use as a feature: every validation and test row has a larger value than
    any training row, so the network would be asked about values it has never
    seen. The time of day does repeat, and fraud has a daily rhythm.

    Time of day is a circle: 23:59 and 00:01 are two minutes apart, but as
    numbers (86,340 and 60 seconds) they look far apart. Placing each time on a
    unit circle fixes that. With

        angle = 2 * pi * (seconds into the day) / SECONDS_PER_DAY

    the two columns are sin(angle) and cos(angle).

    The file does not say what time of day its first transaction was made, so
    "the day" here starts at that first transaction. That is enough: the
    network can learn any shift of the cycle from the two columns together.

    EXERCISE 3. Return an array of shape (rows, 2): column 0 is sin(angle) and
    column 1 is cos(angle). `seconds` can be more than a day, so reduce it to
    seconds into the day first (the `%` operator works on arrays).
    `np.column_stack` joins two columns.
    The tests in tests/test_exercises_3_and_4.py tell you when it is right.
    """

    reduced = seconds % SECONDS_PER_DAY
    angle = 2 * np.pi * reduced / SECONDS_PER_DAY

    return np.column_stack((np.sin(angle), np.cos(angle)))


def feature_names(time_of_day: bool = False) -> tuple[str, ...]:
    """Names of the columns `build_features` returns, in order."""
    names = (*(f"V{i}" for i in range(1, 29)), "log1p(Amount)")
    return (*names, "sin(time of day)", "cos(time of day)") if time_of_day else names


def build_features(transactions: Transactions, time_of_day: bool = False) -> np.ndarray:
    """One row of model inputs per transaction, before scaling.

    Every step here looks at one row at a time and uses no statistic of the
    data, so it is safe to run on all rows before they are split. Scaling does
    use statistics, and is done afterwards by `Standardizer`, from the training
    rows only.

    The amount is replaced by log(1 + amount). Amounts are very uneven: the
    median is 22 and the largest is over 25,000. Left as they are, a handful of
    huge values would dominate the column; the logarithm brings them into a
    range comparable with the other features. The 1 keeps an amount of 0 finite.
    """
    columns = [transactions.components, np.log1p(transactions.amount).reshape(-1, 1)]
    if time_of_day:
        columns.append(time_of_day_features(transactions.seconds))
    return np.column_stack(columns)


@dataclass(frozen=True)
class Standardizer:
    """Shift and scale each column to mean 0 and standard deviation 1.

    A network trains badly when its inputs sit on different scales: the
    starting weights assume inputs of size about 1, and one learning rate has
    to suit every weight.

    The mean and scale are measured on the training rows and then applied,
    unchanged, to the validation and test rows. Measuring them on all rows
    would let information about the future leak into training: the model
    would be scaled by data it is not supposed to have seen yet.
    """

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        """Measure the column means and standard deviations of `x`."""
        x = np.asarray(x, dtype=np.float64)
        # A column with one repeated value has nothing to scale. It is detected
        # by comparing its smallest and largest value, not by a deviation of
        # zero: rounding gives a thousand copies of 0.1 a deviation of about
        # 1e-15, and dividing by that would turn any other value into an
        # enormous number. Such a column is shifted to zero and left unscaled.
        constant = x.max(axis=0) == x.min(axis=0)
        return cls(
            mean=np.where(constant, x[0], x.mean(axis=0)),
            scale=np.where(constant, 1.0, x.std(axis=0)),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply the measured shift and scale to `x`. Does not change `x`."""
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.scale
