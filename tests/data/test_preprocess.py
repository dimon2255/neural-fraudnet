"""Features and scaling: row-wise transforms first, statistics from the training rows only."""

import numpy as np

from fraudnet.data.creditcard import Transactions
from fraudnet.data.preprocess import Standardizer, build_features, feature_names

# ------------------------------------------------------------------ features


def test_features_are_the_components_then_the_log_of_the_amount(make_transactions):
    transactions = make_transactions(rows=50)

    features = build_features(transactions)

    assert features.shape == (50, 29)
    np.testing.assert_array_equal(features[:, :28], transactions.components)
    np.testing.assert_allclose(features[:, 28], np.log(1.0 + transactions.amount), rtol=1e-12)


def test_an_amount_of_zero_stays_finite():
    transactions = Transactions(
        seconds=np.zeros(2),
        components=np.zeros((2, 28)),
        amount=np.array([0.0, 25691.16]),  # the smallest and largest amounts in the real file
        is_fraud=np.zeros(2),
    )

    amounts = build_features(transactions)[:, 28]

    assert amounts[0] == 0.0
    assert 10.0 < amounts[1] < 10.2  # log(25692.16) is about 10.15


def test_features_of_a_row_do_not_depend_on_the_other_rows(make_transactions):
    """What makes it safe to build features before splitting: no statistic is used."""
    transactions = make_transactions(rows=60)
    some = np.array([3, 17, 42])
    subset = Transactions(
        seconds=transactions.seconds[some],
        components=transactions.components[some],
        amount=transactions.amount[some],
        is_fraud=transactions.is_fraud[some],
    )

    np.testing.assert_array_equal(build_features(subset), build_features(transactions)[some])


def test_feature_names_match_the_columns(make_transactions):
    names = feature_names()

    assert len(names) == build_features(make_transactions(rows=5)).shape[1] == 29
    assert names[0] == "V1" and names[27] == "V28" and names[28] == "log1p(Amount)"
    assert feature_names(time_of_day=True)[29:] == ("sin(time of day)", "cos(time of day)")


# ------------------------------------------------------------------- scaling


def test_the_fitted_rows_come_out_with_mean_zero_and_deviation_one():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=[5.0, -3.0, 100.0], scale=[0.1, 2.0, 50.0], size=(1000, 3))

    scaled = Standardizer.fit(x).transform(x)

    np.testing.assert_allclose(scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled.std(axis=0), 1.0, rtol=1e-12)


def test_other_rows_are_scaled_by_the_fitted_statistics_not_their_own():
    train = np.array([[0.0], [2.0], [4.0]])  # mean 2, standard deviation sqrt(8/3)
    later = np.array([[10.0], [12.0]])

    scaled = Standardizer.fit(train).transform(later)

    deviation = np.sqrt(8.0 / 3.0)
    np.testing.assert_allclose(scaled, [[8.0 / deviation], [10.0 / deviation]], rtol=1e-12)
    assert scaled.mean() != 0.0  # it was not re-centred on the later rows


def test_a_constant_column_becomes_zero_instead_of_dividing_by_zero():
    x = np.array([[7.0, 1.0], [7.0, 2.0], [7.0, 3.0]])

    scaler = Standardizer.fit(x)
    scaled = scaler.transform(x)

    assert scaler.scale[0] == 1.0
    np.testing.assert_array_equal(scaled[:, 0], 0.0)
    assert np.isfinite(scaled).all()


def test_transform_leaves_its_input_unchanged():
    x = np.array([[1.0, 2.0], [3.0, 5.0]])
    original = x.copy()

    Standardizer.fit(x).transform(x)

    np.testing.assert_array_equal(x, original)


def test_a_constant_column_that_is_not_a_whole_number_also_becomes_zero():
    # The standard deviation of a thousand copies of 0.1 is not exactly zero in
    # floating point (it is a tiny positive number), so "deviation is zero"
    # does not detect the column.
    train = np.column_stack([np.full(1000, 0.1), np.arange(1000.0)])
    later = np.array([[1.1, 5.0]])

    scaler = Standardizer.fit(train)

    assert scaler.scale[0] == 1.0
    np.testing.assert_array_equal(scaler.transform(train)[:, 0], 0.0)
    np.testing.assert_allclose(scaler.transform(later)[0, 0], 1.0, rtol=1e-12)
