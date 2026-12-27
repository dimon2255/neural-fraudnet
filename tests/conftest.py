"""Shared test helpers: a small stand-in for the dataset file.

No test downloads or needs the real dataset. Tests that read a file build a
small one in the same format: the same header, the same column order, and the
label column in quotes.
"""

import dataclasses

import numpy as np
import pytest

from fraudnet.data.creditcard import COLUMNS, Transactions
from fraudnet.data.pipeline import Part, PreparedData


def synthetic_transactions(rows=1200, fraud_rate=0.05, seed=0, hours=48.0) -> Transactions:
    """Transactions spread evenly over `hours`, with frauds a network can learn to find.

    A fraud has its first two components shifted, and frauds are spread over
    the whole period so that every part of a split by time holds some.
    """
    rng = np.random.default_rng(seed)
    seconds = np.sort(rng.integers(0, int(hours * 3600), size=rows)).astype(np.float64)
    is_fraud = np.zeros(rows)
    is_fraud[:: int(round(1 / fraud_rate))] = 1.0
    components = rng.normal(size=(rows, 28))
    components[:, :2] += 3.0 * is_fraud[:, None]
    amount = np.round(rng.gamma(shape=1.0, scale=80.0, size=rows), 2)
    return Transactions(seconds=seconds, components=components, amount=amount, is_fraud=is_fraud)


def write_creditcard_csv(path, transactions: Transactions) -> None:
    """Write transactions the way the real file is written."""
    lines = [",".join(f'"{name}"' for name in COLUMNS)]
    for i in range(len(transactions)):
        cells = [
            f"{transactions.seconds[i]:.0f}",
            *(repr(float(value)) for value in transactions.components[i]),
            repr(float(transactions.amount[i])),
            f'"{int(transactions.is_fraud[i])}"',
        ]
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def make_transactions():
    """The `synthetic_transactions` function, for tests that need their own sizes."""
    return synthetic_transactions


@pytest.fixture
def write_csv():
    """The `write_creditcard_csv` function."""
    return write_creditcard_csv


@pytest.fixture
def csv_file(tmp_path):
    """A small dataset file in the real format, and the transactions written to it."""
    transactions = synthetic_transactions()
    path = tmp_path / "creditcard.csv"
    write_creditcard_csv(path, transactions)
    return path, transactions


class CountOnly:
    """Stands in for an array that may be counted but never read."""

    def __init__(self, rows, name):
        self.rows = rows
        self.name = name

    def __len__(self):
        return self.rows

    def _refuse(self, *args, **kwargs):
        raise AssertionError(f"the {self.name} part was read")

    __getitem__ = __iter__ = __array__ = sum = reshape = _refuse


def sealed_part(data: PreparedData, name: str) -> PreparedData:
    """The same data with one part replaced by stand-ins that fail when their rows are read."""
    rows = getattr(data, name).rows
    stand_in = Part(x=CountOnly(rows, name), y=CountOnly(rows, name), amount=CountOnly(rows, name))
    return dataclasses.replace(data, **{name: stand_in})


@pytest.fixture
def seal():
    """The `sealed_part` function: `seal(data, "test")` makes the test part unreadable."""
    return sealed_part
