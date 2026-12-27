"""The whole preparation: the right rows in each part, and no information from the future."""

import dataclasses

import numpy as np

from fraudnet.data.pipeline import TEST_FROM, VALIDATION_FROM, prepare
from fraudnet.data.preprocess import build_features


def test_the_default_cuts_are_the_first_day_then_two_half_days():
    assert VALIDATION_FROM == 24 * 3600
    assert TEST_FROM == 36 * 3600


def test_each_part_holds_the_rows_of_its_time_range(make_transactions):
    transactions = make_transactions(rows=1200)
    seconds, labels = transactions.seconds, transactions.is_fraud

    data = prepare(transactions)

    in_train = seconds < VALIDATION_FROM
    in_test = seconds >= TEST_FROM
    in_validation = ~in_train & ~in_test
    assert data.train.rows == in_train.sum()
    assert data.validation.rows == in_validation.sum()
    assert data.test.rows == in_test.sum()
    assert data.train.rows + data.validation.rows + data.test.rows == 1200
    np.testing.assert_array_equal(data.train.y[:, 0], labels[in_train])
    np.testing.assert_array_equal(data.validation.y[:, 0], labels[in_validation])
    np.testing.assert_array_equal(data.test.y[:, 0], labels[in_test])
    assert data.train.frauds == labels[in_train].sum()


def test_each_part_carries_the_amounts_of_its_own_rows_unscaled(make_transactions):
    transactions = make_transactions(rows=1200)
    seconds, amount = transactions.seconds, transactions.amount

    data = prepare(transactions)

    in_train = seconds < VALIDATION_FROM
    in_test = seconds >= TEST_FROM
    np.testing.assert_array_equal(data.train.amount, amount[in_train])
    np.testing.assert_array_equal(data.validation.amount, amount[~in_train & ~in_test])
    np.testing.assert_array_equal(data.test.amount, amount[in_test])
    assert len(set(amount.tolist())) > 1000  # the amounts differ, so a mix-up of rows would show


def test_parts_have_the_shapes_the_engine_expects(make_transactions):
    data = prepare(make_transactions(rows=600))

    for part in (data.train, data.validation, data.test):
        assert part.x.shape == (part.rows, 29)
        assert part.y.shape == (part.rows, 1)
        assert part.amount.shape == (part.rows,)
    assert len(data.feature_names) == 29


def test_features_stay_attached_to_their_own_rows(make_transactions):
    transactions = make_transactions(rows=600)

    data = prepare(transactions)

    in_validation = (transactions.seconds >= VALIDATION_FROM) & (transactions.seconds < TEST_FROM)
    expected = data.standardizer.transform(build_features(transactions)[in_validation])
    np.testing.assert_array_equal(data.validation.x, expected)


def test_the_scaler_is_fitted_on_the_training_rows_only(make_transactions):
    transactions = make_transactions(rows=1200)

    data = prepare(transactions)

    train_features = build_features(transactions)[transactions.seconds < VALIDATION_FROM]
    np.testing.assert_allclose(data.standardizer.mean, train_features.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(data.standardizer.scale, train_features.std(axis=0), rtol=1e-12)
    np.testing.assert_allclose(data.train.x.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(data.train.x.std(axis=0), 1.0, rtol=1e-12)


def test_changing_later_rows_changes_nothing_the_training_sees(make_transactions):
    """The leakage test: the future must not reach the training part or the scaler."""
    transactions = make_transactions(rows=1200)
    later = transactions.seconds >= VALIDATION_FROM
    disturbed = dataclasses.replace(
        transactions,
        components=np.where(later[:, None], 1000.0, transactions.components),
        amount=np.where(later, 99999.0, transactions.amount),
    )

    before, after = prepare(transactions), prepare(disturbed)

    np.testing.assert_array_equal(after.train.x, before.train.x)
    np.testing.assert_array_equal(after.standardizer.mean, before.standardizer.mean)
    np.testing.assert_array_equal(after.standardizer.scale, before.standardizer.scale)
    assert not np.array_equal(after.validation.x, before.validation.x)  # the change was real


def test_custom_cuts_are_used(make_transactions):
    transactions = make_transactions(rows=600)

    data = prepare(transactions, validation_from=10 * 3600, test_from=20 * 3600)

    assert data.train.rows == (transactions.seconds < 10 * 3600).sum()
    assert data.test.rows == (transactions.seconds >= 20 * 3600).sum()
