"""Tests for the two pieces of milestone 5 left as exercises.

Until an exercise is written its tests are reported as `xfail` (expected
failure). Once it is written correctly they are reported as `XPASS`; remove
the marker then, so the test guards the code from that point on.

    python -m pytest tests/test_exercises_9_and_10.py -v

These tests need neither PyTorch, nor a web framework, nor the dataset.
"""

import json
import math

import numpy as np
import pytest

from fraudnet import evaluate, score_engine, train_engine
from fraudnet.data.pipeline import TEST_FROM, VALIDATION_FROM
from fraudnet.data.split import split_by_time
from fraudnet.explain import occlusion_contributions
from fraudnet.monitoring import ScoreMonitor, population_stability_index
from fraudnet.serving import Scorer

exercise_9 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 9: occlusion_contributions is not written yet"
)
exercise_10 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 10: population_stability_index is not written yet"
)


def served(csv_file, tmp_path, *extra):
    """A small run that is trained, scored and evaluated, opened for serving.

    Returns the scorer, the run folder and the raw validation transactions.
    """
    path, transactions = csv_file
    run_dir = tmp_path / "run"
    train_engine.main(
        ["--data", str(path), "--run-dir", str(run_dir), "--epochs", "30", "--lr", "0.01", *extra]
    )
    score_engine.main(["--run-dir", str(run_dir)])
    evaluate.main([str(run_dir)])
    rows = split_by_time(transactions.seconds, VALIDATION_FROM, TEST_FROM).validation
    return (
        Scorer.from_run(run_dir),
        run_dir,
        transactions.components[rows],
        transactions.amount[rows],
    )


# ------------------------------------------------------------------ exercise 9


def linear(weights, bias):
    """A single linear layer as a scoring function: many rows in, one logit per row out."""
    weights = np.asarray(weights, dtype=np.float64)

    def predict(rows):
        assert rows.ndim == 2 and rows.shape[1] == len(weights), "predict takes rows of features"
        return rows @ weights + bias

    return predict


@exercise_9
def test_a_hand_worked_linear_layer():
    predict = linear([2.0, -1.0, 0.5], bias=0.3)
    x = np.array([1.0, 3.0, -2.0])

    contributions = occlusion_contributions(predict, x)

    # The score is 2*1 - 1*3 + 0.5*(-2) + 0.3 = -1.7. With the first feature
    # set to 0 it is -3.7, so that feature pushed it up by 2. For a linear
    # layer every contribution is the weight times the value.
    np.testing.assert_allclose(contributions, [2.0, -3.0, -1.0], rtol=1e-12)


@exercise_9
def test_for_a_linear_layer_the_contributions_add_up_to_the_score_less_the_bias():
    rng = np.random.default_rng(0)
    weights, bias = rng.normal(size=29), 0.75
    predict = linear(weights, bias)
    x = rng.normal(size=29)

    contributions = occlusion_contributions(predict, x)

    np.testing.assert_allclose(contributions, weights * x, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(contributions.sum(), predict(x[None, :])[0] - bias, rtol=1e-9)


@exercise_9
def test_a_hand_worked_layer_that_is_not_linear():
    """The score is the sum of the features, or 0 when that sum is negative."""

    def predict(rows):
        return np.maximum(rows.sum(axis=1), 0.0)

    x = np.array([2.0, -3.0, 0.5])

    contributions = occlusion_contributions(predict, x)

    # The sum is -0.5, so the score is 0. Without the 2 the sum is -2.5 and
    # the score is still 0: no contribution. Without the -3 the sum is 2.5
    # and so is the score: that feature held the score down by 2.5. Without
    # the 0.5 the sum is -1 and the score is 0 again.
    assert contributions.tolist() == [0.0, -2.5, 0.0]
    # Here the contributions do not add up to the score, as they do for a linear layer.


@exercise_9
def test_a_feature_at_its_training_average_contributes_nothing():
    predict = linear([2.0, -1.0, 0.5, 4.0], bias=0.3)

    contributions = occlusion_contributions(predict, np.array([1.0, 0.0, -2.0, 0.0]))

    assert abs(contributions[1]) < 1e-12 and abs(contributions[3]) < 1e-12
    assert abs(contributions[0]) > 1.0 and abs(contributions[2]) > 0.5


@exercise_9
def test_there_is_one_contribution_per_feature():
    contributions = occlusion_contributions(linear(np.ones(7), bias=0.0), np.arange(7.0))

    assert isinstance(contributions, np.ndarray)
    assert contributions.shape == (7,)
    assert contributions.dtype == np.float64


@exercise_9
def test_the_transaction_itself_is_not_changed():
    x = np.array([1.0, 3.0, -2.0])

    occlusion_contributions(linear([2.0, -1.0, 0.5], bias=0.3), x)

    assert x.tolist() == [1.0, 3.0, -2.0]


@exercise_9
def test_each_feature_is_set_to_zero_on_its_own():
    """A scoring function in which two features only matter together."""

    def predict(rows):
        return rows[:, 0] * rows[:, 1] + rows[:, 2]

    contributions = occlusion_contributions(predict, np.array([2.0, 5.0, 1.0]))

    # The score is 2 * 5 + 1 = 11. Set either of the first two to 0 and the
    # product is gone: each of them "contributes" the whole 10.
    assert contributions.tolist() == [10.0, 10.0, 1.0]


@exercise_9
def test_a_served_linear_model_explains_itself_by_weight_times_input(csv_file, tmp_path):
    """Through the scoring core, with a trained model that has no hidden layer."""
    scorer, run_dir, components, amount = served(csv_file, tmp_path, "--hidden")

    scored = scorer.score(components[:20], amount[:20], explain=True)

    with np.load(run_dir / "model.npz") as saved:
        weights, bias = saved["parameter_0"][:, 0], saved["parameter_1"]
        scaled = (
            np.column_stack([components[:20], np.log1p(amount[:20])]) - saved["mean"]
        ) / saved["scale"]
    assert weights.shape == (29,) and bias.shape == (1,)
    np.testing.assert_allclose(scored.contributions, scaled * weights, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        scored.contributions.sum(axis=1), scored.logits - bias[0], rtol=1e-9, atol=1e-12
    )


@exercise_9
def test_a_served_network_points_at_the_features_the_frauds_were_planted_in(csv_file, tmp_path):
    """The small dataset's frauds differ from the rest in V1 and V2 and in nothing else."""
    scorer, _, components, amount = served(csv_file, tmp_path)
    flagged = np.flatnonzero(scorer.score(components, amount).flagged_by_cut)
    assert flagged.size >= 5

    scored = scorer.score(components[flagged], amount[flagged], explain=True)

    assert scored.contributions.shape == (flagged.size, 29)
    mean = scored.contributions.mean(axis=0)
    assert set(np.argsort(-mean)[:2].tolist()) == {0, 1}  # V1 and V2 lead
    assert mean[0] > 1.0 and mean[1] > 1.0


# ----------------------------------------------------------------- exercise 10


@exercise_10
def test_two_identical_spreads_score_zero():
    assert population_stability_index([50, 30, 20], [50, 30, 20]) == 0.0


@exercise_10
def test_only_the_shares_matter_not_the_totals():
    # Whichever of the two totals is the larger.
    assert population_stability_index([500, 300, 200], [5, 3, 2]) == pytest.approx(0.0, abs=1e-12)
    assert population_stability_index([5, 3, 2], [500, 300, 200]) == pytest.approx(0.0, abs=1e-12)
    hand_worked = population_stability_index([50, 50], [80, 20])
    assert population_stability_index([1000, 1000], [8, 2]) == pytest.approx(hand_worked)
    assert population_stability_index([5, 5], [800, 200]) == pytest.approx(hand_worked)
    assert hand_worked > 0.1


@exercise_10
def test_a_hand_worked_index():
    # Shares 0.5 and 0.5 then, 0.8 and 0.2 now:
    #   (0.8 - 0.5) * ln(0.8 / 0.5)  +  (0.2 - 0.5) * ln(0.2 / 0.5)
    # = 0.3 * ln(1.6) + 0.3 * ln(2.5) = 0.3 * ln(4)
    assert population_stability_index([50, 50], [80, 20]) == pytest.approx(0.3 * math.log(4.0))


@exercise_10
def test_it_does_not_matter_which_spread_is_called_the_reference():
    then, now = [400, 300, 150, 100, 40, 10], [300, 320, 180, 120, 60, 20]

    assert population_stability_index(then, now) == pytest.approx(
        population_stability_index(now, then)
    )
    assert population_stability_index(then, now) > 0.01


@exercise_10
def test_the_index_is_never_negative_and_grows_as_the_spreads_move_apart():
    rng = np.random.default_rng(0)
    for _ in range(50):
        then, now = rng.integers(1, 500, size=6), rng.integers(1, 500, size=6)
        assert population_stability_index(then, now) >= 0.0

    near = population_stability_index([50, 50], [60, 40])
    far = population_stability_index([50, 50], [90, 10])
    assert 0.0 < near < far


@exercise_10
def test_an_empty_band_is_counted_as_the_floor():
    # Shares 1 and 0 then, 0.5 and 0.5 now. The 0 is raised to the floor:
    #   (0.5 - 1) * ln(0.5 / 1)  +  (0.5 - floor) * ln(0.5 / floor)
    with_default = 0.5 * math.log(2.0) + (0.5 - 1e-4) * math.log(0.5 / 1e-4)
    with_one_in_a_hundred = 0.5 * math.log(2.0) + (0.5 - 0.01) * math.log(0.5 / 0.01)

    assert population_stability_index([100, 0], [50, 50]) == pytest.approx(with_default)
    assert population_stability_index([100, 0], [50, 50], floor=0.01) == pytest.approx(
        with_one_in_a_hundred
    )
    # On the other side too: the band that is empty now.
    assert population_stability_index([50, 50], [100, 0], floor=0.01) == pytest.approx(
        with_one_in_a_hundred
    )
    assert math.isfinite(population_stability_index([100, 0, 0], [0, 0, 100]))


@exercise_10
def test_a_share_above_the_floor_is_left_as_it_is():
    # 2 in 100 is above a floor of 0.01 and below a floor of 0.05.
    untouched = population_stability_index([98, 2], [50, 50], floor=0.01)
    raised = population_stability_index([98, 2], [50, 50], floor=0.05)

    expected = (0.5 - 0.98) * math.log(0.5 / 0.98) + (0.5 - 0.02) * math.log(0.5 / 0.02)
    assert untouched == pytest.approx(expected)
    assert raised < untouched


@exercise_10
def test_the_index_is_a_plain_float_whatever_the_counts_are_given_as():
    as_lists = population_stability_index([50, 50], [80, 20])
    as_arrays = population_stability_index(np.array([50, 50]), np.array([80, 20]))

    assert type(as_lists) is float and type(as_arrays) is float
    assert as_lists == as_arrays


@exercise_10
def test_the_counts_are_not_changed():
    then, now = np.array([100, 0]), np.array([50, 50])

    population_stability_index(then, now)

    assert then.tolist() == [100, 0] and now.tolist() == [50, 50]


@exercise_10
def test_a_service_that_scores_the_validation_rows_again_has_not_drifted(csv_file, tmp_path):
    """Through the scoring core and the monitor, with a trained model."""
    scorer, _, components, amount = served(csv_file, tmp_path)
    monitor = ScoreMonitor.from_validation(scorer.validation)

    monitor.record(scorer.score(components, amount).probabilities)
    report = monitor.report()

    assert report["served_rows"] == report["reference_rows"] == len(amount)
    assert report["population_stability_index"] == pytest.approx(0.0, abs=1e-12)
    json.dumps(report, allow_nan=False)


@exercise_10
def test_a_service_that_only_sees_the_flagged_rows_has_drifted(csv_file, tmp_path):
    scorer, _, components, amount = served(csv_file, tmp_path)
    monitor = ScoreMonitor.from_validation(scorer.validation)
    scored = scorer.score(components, amount)
    flagged = scored.flagged_by_cut
    assert 5 <= flagged.sum() < len(amount) / 2

    monitor.record(scored.probabilities[flagged])

    # Far above the 0.25 that the rule of thumb reads as "look into it".
    assert monitor.report()["population_stability_index"] > 1.0
