"""Facts about the real dataset file that the documentation states.

These tests need `data/creditcard.csv` and are skipped when it is absent, as
the PyTorch parity tests are skipped without PyTorch. Download the file with
`python -m fraudnet.data.creditcard`.
"""

from pathlib import Path

import numpy as np
import pytest

from fraudnet.data.creditcard import DEFAULT_PATH, SHA256, load_transactions, sha256_of
from fraudnet.data.pipeline import prepare

REAL_FILE = Path(__file__).resolve().parents[2] / DEFAULT_PATH

pytestmark = pytest.mark.skipif(
    not REAL_FILE.exists(), reason=f"the dataset file is not at {REAL_FILE}"
)


@pytest.fixture(scope="module")
def transactions():
    return load_transactions(REAL_FILE)


def test_the_file_is_the_one_the_checksum_names():
    assert sha256_of(REAL_FILE) == SHA256


def test_row_and_fraud_counts(transactions):
    assert len(transactions) == 284_807
    assert int(transactions.is_fraud.sum()) == 492


def test_the_file_covers_48_hours_in_time_order(transactions):
    assert transactions.seconds.min() == 0
    assert transactions.seconds.max() == 172_792  # eight seconds short of 48 hours
    assert np.all(np.diff(transactions.seconds) >= 0)


def test_amounts(transactions):
    assert transactions.amount.min() == 0.0
    assert transactions.amount.max() == 25_691.16
    assert np.median(transactions.amount) == 22.0


def test_duplicate_rows_as_documented(transactions):
    table = np.column_stack(
        [transactions.seconds, transactions.components, transactions.amount, transactions.is_fraud]
    )

    unique_rows, counts = np.unique(table, axis=0, return_counts=True)

    assert len(table) - len(unique_rows) == 1081  # extra copies
    assert int(np.sum(counts > 1)) == 773  # groups of identical rows
    assert int(np.sum((counts - 1) * unique_rows[:, -1])) == 19  # extra copies that are fraud


def test_the_split_by_time_as_documented(transactions):
    data = prepare(transactions)

    assert (data.train.rows, data.train.frauds) == (144_786, 281)
    assert (data.validation.rows, data.validation.frauds) == (47_445, 96)
    assert (data.test.rows, data.test.frauds) == (92_576, 115)
    assert data.train.x.shape[1] == 29
