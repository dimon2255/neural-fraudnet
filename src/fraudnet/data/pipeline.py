"""From the loaded file to the three arrays a training run needs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .creditcard import Transactions
from .preprocess import Standardizer, build_features, feature_names
from .split import split_by_time

__all__ = ["TEST_FROM", "VALIDATION_FROM", "Part", "PreparedData", "prepare"]

# The file covers 48 hours. Training gets the first full day, so the network
# sees every hour of the daily cycle once; the second day is halved between
# validation and test. See docs/adr/003.
VALIDATION_FROM = 24 * 3600
TEST_FROM = 36 * 3600


@dataclass(frozen=True)
class Part:
    """One part of the split, ready for the network."""

    x: np.ndarray  # (rows, features), scaled
    y: np.ndarray  # (rows, 1), 1.0 for fraud
    # (rows,) the amounts as the file gives them. `x` holds the amount too, but
    # as a scaled logarithm; the evaluation counts costs in money and needs this.
    amount: np.ndarray

    @property
    def rows(self) -> int:
        return len(self.x)

    @property
    def frauds(self) -> int:
        return int(self.y.sum())


@dataclass(frozen=True)
class PreparedData:
    train: Part
    validation: Part
    test: Part
    standardizer: Standardizer
    feature_names: tuple[str, ...]


def prepare(
    transactions: Transactions,
    validation_from: float = VALIDATION_FROM,
    test_from: float = TEST_FROM,
    time_of_day: bool = False,
) -> PreparedData:
    """Build features, split by time, and scale with the training rows' statistics.

    The order matters. Features that need no statistics are built first, the
    rows are split, and only then is the scaler fitted, on the training part
    alone. The validation and test parts are transformed with that same
    scaler and never contribute to it.
    """
    features = build_features(transactions, time_of_day=time_of_day)
    labels = transactions.is_fraud.reshape(-1, 1)
    split = split_by_time(transactions.seconds, validation_from, test_from)

    standardizer = Standardizer.fit(features[split.train])

    def part(rows: np.ndarray) -> Part:
        return Part(
            x=standardizer.transform(features[rows]),
            y=labels[rows],
            amount=transactions.amount[rows],
        )

    return PreparedData(
        train=part(split.train),
        validation=part(split.validation),
        test=part(split.test),
        standardizer=standardizer,
        feature_names=feature_names(time_of_day),
    )
