"""Probabilities, the loss, the reliability table and Platt scaling."""

import math

import numpy as np
import pytest

from fraudnet.engine import Tensor, bce_with_logits
from fraudnet.evaluation import BANDS, PlattScaling, log_loss, probability, reliability_table
from fraudnet.metrics import average_precision


def draw(true_logits, seed=0):
    """Labels drawn so that `true_logits` are exactly the right logits for them."""
    rng = np.random.default_rng(seed)
    return (rng.uniform(size=true_logits.shape) < 1 / (1 + np.exp(-true_logits))).astype(float)


# ---------------------------------------------------------------- probability


def test_probability_is_the_logistic_function():
    logits = np.array([-3.0, -0.5, 0.0, 0.5, 3.0])

    np.testing.assert_allclose(probability(logits), 1 / (1 + np.exp(-logits)), rtol=1e-15)
    assert probability(0.0) == 0.5
    assert probability(math.log(3)) == pytest.approx(0.75)


def test_probability_copes_with_extreme_logits_without_a_warning():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        p = probability(np.array([-1000.0, -40.0, 40.0, 1000.0]))

    assert p[0] == 0.0 and p[3] == 1.0
    assert p[1] == pytest.approx(math.exp(-40), rel=1e-12)
    assert 1 - p[2] == pytest.approx(math.exp(-40), rel=1e-3)


def test_probability_of_a_negated_logit_is_the_complement():
    logits = np.linspace(-8, 8, 33)

    np.testing.assert_allclose(probability(-logits), 1 - probability(logits), atol=1e-15)


# ------------------------------------------------------------------- log loss


def test_log_loss_hand_worked():
    assert log_loss([1, 0], [0.0, 0.0]) == pytest.approx(math.log(2))
    # p = 0.75 for a fraud costs -log(0.75); for a genuine row, -log(0.25).
    assert log_loss([1], [math.log(3)]) == pytest.approx(-math.log(0.75))
    assert log_loss([0], [math.log(3)]) == pytest.approx(-math.log(0.25))


def test_log_loss_is_the_mean_cross_entropy_of_the_probabilities():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=500) * 3
    labels = (rng.uniform(size=500) < 0.3).astype(float)
    p = 1 / (1 + np.exp(-logits))

    expected = -np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p))

    assert log_loss(labels, logits) == pytest.approx(expected, rel=1e-12)


def test_log_loss_is_the_loss_the_engine_trains_on():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(300, 1)) * 4
    labels = (rng.uniform(size=(300, 1)) < 0.2).astype(float)

    engine = bce_with_logits(Tensor(logits), labels).item()

    assert log_loss(labels, logits) == pytest.approx(engine, rel=1e-12)


def test_log_loss_stays_finite_for_a_confident_wrong_answer():
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert log_loss([0], [1000.0]) == pytest.approx(1000.0)
        assert log_loss([1], [-1000.0]) == pytest.approx(1000.0)
        assert log_loss([1], [1000.0]) == pytest.approx(0.0, abs=1e-300)


# ---------------------------------------------------------- reliability table


def test_a_hand_worked_reliability_table():
    probabilities = [0.05, 0.15, 0.45, 0.55, 0.60, 0.95]
    labels = [0, 0, 1, 0, 1, 1]

    table = reliability_table(labels, probabilities, edges=(0.0, 0.5, 0.9, 1.0))

    assert [(band.low, band.high) for band in table] == [(0.0, 0.5), (0.5, 0.9), (0.9, 1.0)]
    assert [band.rows for band in table] == [3, 2, 1]
    assert [band.frauds for band in table] == [1, 1, 1]
    assert table[0].mean_probability == pytest.approx((0.05 + 0.15 + 0.45) / 3)
    assert table[1].mean_probability == pytest.approx((0.55 + 0.60) / 2)
    assert [band.fraud_rate for band in table] == pytest.approx([1 / 3, 1 / 2, 1.0])


def test_a_probability_on_an_edge_belongs_to_the_band_above_it():
    table = reliability_table([1, 1, 1], [0.5, 0.9, 1.0], edges=(0.0, 0.5, 0.9, 1.0))

    assert [band.rows for band in table] == [0, 1, 2]


def test_zero_and_one_are_inside_the_table():
    table = reliability_table([0, 1], [0.0, 1.0])

    assert table[0].rows == 1 and table[-1].rows == 1
    assert sum(band.rows for band in table) == 2


def test_an_empty_band_has_no_mean_and_no_rate():
    table = reliability_table([0, 1], [0.2, 0.95], edges=(0.0, 0.5, 0.9, 1.0))

    assert table[1].rows == 0 and table[1].frauds == 0
    assert math.isnan(table[1].mean_probability)
    assert math.isnan(table[1].fraud_rate)


def test_the_default_bands_are_the_ones_the_decision_record_names():
    table = reliability_table([0, 1], [0.2, 0.95])

    assert BANDS == (0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0)
    assert [band.low for band in table] == list(BANDS[:-1])
    assert [band.high for band in table] == list(BANDS[1:])


def test_the_bands_account_for_every_row_and_every_fraud():
    rng = np.random.default_rng(2)
    probabilities = rng.beta(0.3, 3.0, size=2000)
    labels = (rng.uniform(size=2000) < probabilities).astype(float)

    table = reliability_table(labels, probabilities)

    assert sum(band.rows for band in table) == 2000
    assert sum(band.frauds for band in table) == labels.sum()
    total = sum(band.rows * band.mean_probability for band in table if band.rows)
    assert total == pytest.approx(probabilities.sum())
    for band in table:
        inside = (probabilities >= band.low) & (probabilities < band.high)
        assert band.rows == inside.sum()
        assert band.frauds == labels[inside].sum()


@pytest.mark.parametrize(
    "edges", [(0.1, 0.5, 1.0), (0.0, 0.5, 0.9), (0.0, 0.5, 0.5, 1.0), (0, 1, 0.5)]
)
def test_band_edges_must_rise_from_zero_to_one(edges):
    with pytest.raises(ValueError, match="rise from 0 to 1"):
        reliability_table([0, 1], [0.2, 0.9], edges=edges)


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_the_table_takes_probabilities_and_not_logits(bad):
    with pytest.raises(ValueError, match="between 0 and 1"):
        reliability_table([0, 1], [0.5, bad])


# ------------------------------------------------------------- Platt scaling


def test_scaling_is_a_slope_and_an_intercept_applied_to_the_logit():
    scaling = PlattScaling(slope=0.5, intercept=-2.0)

    np.testing.assert_array_equal(scaling([-4.0, 0.0, 6.0]), [-4.0, -2.0, 1.0])


def test_scores_that_are_already_right_are_left_almost_alone():
    true_logits = np.random.default_rng(0).normal(size=200_000) * 2 - 2
    labels = draw(true_logits)

    scaling = PlattScaling.fit(labels, true_logits)

    assert scaling.slope == pytest.approx(1.0, abs=0.03)
    assert scaling.intercept == pytest.approx(0.0, abs=0.05)


def test_a_known_distortion_is_undone():
    """The model reports 2 * (true logit) + 3: too sure of itself, and seeing fraud everywhere."""
    true_logits = np.random.default_rng(1).normal(size=200_000) * 2 - 2
    labels = draw(true_logits, seed=1)
    reported = 2 * true_logits + 3

    scaling = PlattScaling.fit(labels, reported)

    # true = (reported - 3) / 2 = 0.5 * reported - 1.5
    assert scaling.slope == pytest.approx(0.5, abs=0.02)
    assert scaling.intercept == pytest.approx(-1.5, abs=0.05)


def distorted_case(seed=2, rows=5000):
    true_logits = np.random.default_rng(seed).normal(size=rows) * 1.5 - 3
    return draw(true_logits, seed=seed), 1.7 * true_logits + 2.5


def test_the_fit_is_at_the_bottom_of_the_loss():
    labels, logits = distorted_case()

    scaling = PlattScaling.fit(labels, logits)

    error = probability(scaling(logits)) - labels
    assert abs(np.mean(error)) < 1e-9
    assert abs(np.mean(error * logits)) < 1e-9
    best = log_loss(labels, scaling(logits))
    for slope, intercept in [(1e-3, 0), (-1e-3, 0), (0, 1e-3), (0, -1e-3)]:
        nearby = PlattScaling(scaling.slope + slope, scaling.intercept + intercept)
        assert log_loss(labels, nearby(logits)) > best


def test_the_fit_is_never_worse_than_changing_nothing():
    labels, logits = distorted_case(seed=3)

    scaling = PlattScaling.fit(labels, logits)

    assert log_loss(labels, scaling(logits)) < log_loss(labels, logits)


def test_corrected_probabilities_add_up_to_the_number_of_frauds():
    labels, logits = distorted_case(seed=4)

    scaling = PlattScaling.fit(labels, logits)

    assert probability(logits).sum() > 2 * labels.sum()  # before: far too many
    assert probability(scaling(logits)).sum() == pytest.approx(labels.sum(), rel=1e-8)


def test_the_correction_does_not_change_the_ranking():
    labels, logits = distorted_case(seed=5)

    scaling = PlattScaling.fit(labels, logits)

    assert scaling.slope > 0
    assert average_precision(labels, scaling(logits)) == average_precision(labels, logits)


def test_scores_that_are_all_the_same_become_the_fraud_rate():
    labels = np.array([1.0] * 30 + [0.0] * 70)
    logits = np.full(100, 4.0)

    scaling = PlattScaling.fit(labels, logits)

    np.testing.assert_allclose(probability(scaling(logits)), 0.3, rtol=1e-8)


def test_scores_that_separate_the_classes_perfectly_still_give_finite_numbers():
    labels = np.array([0.0] * 50 + [1.0] * 50)
    logits = np.r_[np.linspace(-3, -1, 50), np.linspace(1, 3, 50)]

    scaling = PlattScaling.fit(labels, logits)

    assert math.isfinite(scaling.slope) and math.isfinite(scaling.intercept)
    assert scaling.slope > 1
    assert log_loss(labels, scaling(logits)) < 0.01


def test_extreme_scores_do_not_break_the_fit():
    """A tree model can be this sure of itself: logits of plus and minus 40."""
    rng = np.random.default_rng(6)
    labels = (rng.uniform(size=4000) < 0.05).astype(float)
    wrong = rng.uniform(size=4000) < 0.02
    logits = np.where((labels == 1) ^ wrong, 40.0, -40.0) + rng.normal(size=4000)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scaling = PlattScaling.fit(labels, logits)

    assert 0 < scaling.slope < 0.5  # pulled a long way back towards the middle
    assert probability(scaling(logits)).sum() == pytest.approx(labels.sum(), rel=1e-6)
    assert log_loss(labels, scaling(logits)) < log_loss(labels, logits) / 5


def test_scores_of_exactly_plus_and_minus_40_are_corrected_to_what_happened():
    """Two scores only, each as sure as a score can be, and each sometimes wrong.

    A fit that starts from "change nothing" fails here without an error: at
    plus and minus 40 every probability is 0 or 1 to 17 digits, the loss is
    flat there, and the search cannot leave its starting point.
    """
    labels = np.r_[np.ones(50), np.zeros(10), np.ones(10), np.zeros(930)]
    logits = np.r_[np.full(60, 40.0), np.full(940, -40.0)]

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        scaling = PlattScaling.fit(labels, logits)

    # The best any correction can do: give each score the share of frauds among its rows.
    assert probability(scaling(40.0)) == pytest.approx(50 / 60, rel=1e-6)
    assert probability(scaling(-40.0)) == pytest.approx(10 / 940, rel=1e-6)
    lowest = -(50 * np.log(50 / 60) + 10 * np.log(10 / 60)) / 1000
    lowest -= (10 * np.log(10 / 940) + 930 * np.log(930 / 940)) / 1000
    assert log_loss(labels, scaling(logits)) == pytest.approx(lowest, rel=1e-9)
    assert log_loss(labels, logits) > 5 * lowest  # uncorrected, the loss is far higher


@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 1, 1]])
def test_fitting_needs_both_classes(labels):
    with pytest.raises(ValueError, match="both frauds and genuine rows"):
        PlattScaling.fit(labels, [0.1, 0.2, 0.3])
