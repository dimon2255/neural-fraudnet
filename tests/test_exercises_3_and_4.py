"""Tests for the two pieces of milestone 2 left as exercises.

Until an exercise is written its tests are reported as `xfail` (expected
failure). Once it is written correctly they are reported as `XPASS`; remove
the marker then, so the test guards the code from that point on.
"""

import numpy as np
import pytest

from fraudnet.data.preprocess import SECONDS_PER_DAY, build_features, time_of_day_features
from fraudnet.training import should_stop

exercise_3 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 3: time_of_day_features is not written yet"
)
exercise_4 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 4: should_stop is not written yet"
)

# ------------------------------------------------------------------ exercise 3


@exercise_3
def test_time_of_day_is_two_columns_on_the_unit_circle():
    seconds = np.linspace(0.0, 2.5 * SECONDS_PER_DAY, 500)

    features = time_of_day_features(seconds)

    assert features.shape == (500, 2)
    np.testing.assert_allclose((features**2).sum(axis=1), 1.0, rtol=1e-12)


@exercise_3
def test_time_of_day_at_the_quarter_points_of_the_day():
    hours = np.array([0.0, 6.0, 12.0, 18.0])

    features = time_of_day_features(hours * 3600)

    # Column 0 is the sine and column 1 the cosine of the angle around the day.
    np.testing.assert_allclose(features[:, 0], [0.0, 1.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(features[:, 1], [1.0, 0.0, -1.0, 0.0], atol=1e-12)


@exercise_3
def test_the_same_time_on_another_day_gives_the_same_features():
    seconds = np.array([0.0, 3_600.0, 40_000.0, 86_399.0])

    np.testing.assert_allclose(
        time_of_day_features(seconds + SECONDS_PER_DAY), time_of_day_features(seconds), atol=1e-9
    )


@exercise_3
def test_just_before_and_just_after_midnight_are_close():
    before, after = time_of_day_features(np.array([SECONDS_PER_DAY - 60.0, 60.0]))

    assert np.linalg.norm(before - after) < 0.01  # two minutes apart on a 24-hour circle


@exercise_3
def test_build_features_appends_the_two_columns_when_asked(make_transactions):
    transactions = make_transactions(rows=40)

    features = build_features(transactions, time_of_day=True)

    assert features.shape == (40, 31)
    np.testing.assert_array_equal(features[:, :29], build_features(transactions))
    np.testing.assert_array_equal(features[:, 29:], time_of_day_features(transactions.seconds))


# ------------------------------------------------------------------ exercise 4


@exercise_4
@pytest.mark.parametrize(
    ("scores", "patience", "expected"),
    [
        ([0.5, 0.4, 0.3], 2, True),  # two epochs in a row without beating 0.5
        ([0.5, 0.4, 0.6], 2, False),  # the last epoch beat it
        ([0.5, 0.4], 2, False),  # only one epoch has failed so far
        ([0.5], 2, False),  # nothing to compare with yet
        ([0.5], 1, False),
        ([0.5, 0.4], 1, True),
        ([0.5, 0.6], 1, False),
        ([0.5, 0.6, 0.6, 0.6], 2, True),  # equal to the best is not an improvement
        ([0.3, 0.5, 0.4, 0.45], 2, True),  # the best, 0.5, is two epochs old
        ([0.3, 0.5, 0.4, 0.45], 3, False),  # with more patience there is still time
        ([0.3, 0.5, 0.4, 0.45, 0.2], 3, True),
        ([0.1, 0.2, 0.3, 0.4, 0.5], 2, False),  # still improving every epoch
        ([0.5, 0.1, 0.6, 0.2, 0.3], 2, True),  # a later best, 0.6, then two failures
    ],
)
def test_should_stop(scores, patience, expected):
    assert should_stop(scores, patience) is expected
