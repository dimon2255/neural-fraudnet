"""Tests for the two pieces of milestone 4 left as exercises.

Until an exercise is written its tests are reported as `xfail` (expected
failure). Once it is written correctly they are reported as `XPASS`; remove
the marker then, so the test guards the code from that point on.

    python -m pytest tests/test_exercises_7_and_8.py -v
"""

import json

import numpy as np
import pytest

from fraudnet import evaluate, score_engine, train_engine
from fraudnet.evaluation import bootstrap_interval, load_scores
from fraudnet.metrics import average_precision, roc_auc

exercise_7 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 7: roc_auc is not written yet"
)
exercise_8 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 8: bootstrap_interval is not written yet"
)


def scored_run(csv_file, tmp_path):
    """A small trained run with its validation part scored."""
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train_engine.main(["--data", str(path), "--run-dir", str(run_dir), "--epochs", "3"])
    score_engine.main(["--run-dir", str(run_dir)])
    return run_dir


# ------------------------------------------------------------------ exercise 7


def ranking(seed=0, rows=2000, fraud_rate=0.1, lift=1.5, decimals=None):
    """Labels, and scores that rank the frauds above the genuine rows, imperfectly."""
    rng = np.random.default_rng(seed)
    labels = (rng.uniform(size=rows) < fraud_rate).astype(np.float64)
    labels[:2] = [1.0, 0.0]  # both kinds are there, whatever the seed
    scores = rng.normal(size=rows) + lift * labels
    if decimals is not None:
        scores = np.round(scores, decimals)
    return labels, scores


@exercise_7
def test_a_hand_worked_area():
    labels = [1, 0, 1, 0]
    scores = [0.9, 0.8, 0.7, 0.1]

    # Four pairs. The fraud at 0.9 is above both genuine rows. The fraud at
    # 0.7 is above the one at 0.1 and below the one at 0.8. Three of four.
    assert roc_auc(labels, scores) == 0.75


@exercise_7
def test_every_fraud_on_top_scores_one_and_every_fraud_at_the_bottom_scores_zero():
    labels = [0, 0, 0, 1, 1]

    assert roc_auc(labels, [1, 2, 3, 4, 5]) == 1.0
    assert roc_auc(labels, [5, 4, 3, 2, 1]) == 0.0


@exercise_7
def test_a_pair_with_equal_scores_counts_as_half():
    assert roc_auc([1, 0], [0.5, 0.5]) == 0.5
    assert roc_auc([1, 1, 0, 0, 0], [7, 7, 7, 7, 7]) == 0.5
    # Pairs: 2 above 1, 2 above 0, 1 level with 1, 1 above 0. That is 3.5 of 4.
    assert roc_auc([1, 1, 0, 0], [2, 1, 1, 0]) == 0.875


@exercise_7
def test_the_area_is_a_plain_float():
    assert type(roc_auc([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1])) is float


@exercise_7
@pytest.mark.parametrize("decimals", [None, 1, 0])
def test_only_the_order_of_the_scores_matters(decimals):
    labels, scores = ranking(decimals=decimals)

    area = roc_auc(labels, scores)

    assert roc_auc(labels, 10 * scores + 3) == area
    assert roc_auc(labels, 1 / (1 + np.exp(-scores))) == pytest.approx(area, abs=1e-12)
    assert 0.7 < area < 0.95


@exercise_7
@pytest.mark.parametrize("decimals", [None, 0])
def test_turning_the_scores_upside_down_gives_the_rest_of_the_area(decimals):
    labels, scores = ranking(seed=1, decimals=decimals)

    assert roc_auc(labels, -scores) == pytest.approx(1 - roc_auc(labels, scores), abs=1e-12)


@exercise_7
@pytest.mark.parametrize("decimals", [None, 0])
def test_swapping_the_two_classes_gives_the_rest_of_the_area(decimals):
    labels, scores = ranking(seed=2, decimals=decimals)

    assert roc_auc(1 - labels, scores) == pytest.approx(1 - roc_auc(labels, scores), abs=1e-12)


@exercise_7
def test_the_order_of_the_rows_does_not_matter():
    labels, scores = ranking(seed=3, decimals=1)
    shuffle = np.random.default_rng(0).permutation(len(labels))

    assert roc_auc(labels[shuffle], scores[shuffle]) == pytest.approx(
        roc_auc(labels, scores), abs=1e-12
    )


@exercise_7
@pytest.mark.parametrize("fraud_rate", [0.5, 0.05, 0.005])
def test_a_random_ranking_scores_about_a_half_whatever_the_fraud_rate(fraud_rate):
    labels, scores = ranking(seed=4, rows=40_000, fraud_rate=fraud_rate, lift=0.0)

    assert roc_auc(labels, scores) == pytest.approx(0.5, abs=0.06)
    # Average precision is different: for a random ranking it is about the fraud rate.
    assert average_precision(labels, scores) < 3 * fraud_rate + 0.01


@exercise_7
def test_the_area_flatters_a_model_on_rare_fraud():
    """Ten frauds among 10,000 genuine rows, each fraud above 99 in 100 of them.

    That is an area of 0.99. It also puts about 100 genuine rows above every
    fraud, so that most of what gets flagged is a false alarm.
    """
    genuine = np.arange(10_000, dtype=np.float64)
    frauds = np.linspace(9_890.5, 9_909.5, 10)  # between genuine rows: no ties
    labels = np.r_[np.zeros(10_000), np.ones(10)]
    scores = np.r_[genuine, frauds]

    assert roc_auc(labels, scores) == pytest.approx(0.99, abs=0.001)
    assert average_precision(labels, scores) < 0.06


@exercise_7
def test_model_output_of_shape_rows_by_one_is_accepted():
    labels, scores = ranking(seed=5)

    assert roc_auc(labels.reshape(-1, 1), scores.reshape(-1, 1)) == roc_auc(labels, scores)


@exercise_7
@pytest.mark.parametrize("labels", [[0, 0, 0], [1, 1, 1]])
def test_the_area_needs_a_fraud_and_a_genuine_row(labels):
    with pytest.raises(ValueError):
        roc_auc(labels, [0.1, 0.2, 0.3])


@exercise_7
@pytest.mark.parametrize("decimals", [None, 1, 0])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_area_matches_scikit_learn(seed, decimals):
    reference = pytest.importorskip("sklearn.metrics")
    labels, scores = ranking(seed=seed, fraud_rate=0.03, decimals=decimals)

    assert roc_auc(labels, scores) == pytest.approx(
        reference.roc_auc_score(labels, scores), abs=1e-12
    )


@exercise_7
def test_the_area_is_computed_on_a_part_the_size_of_the_validation_part():
    """47,445 rows with 96 frauds: 4.5 million pairs."""
    labels, scores = ranking(seed=6, rows=47_445, fraud_rate=0.002, lift=3.0)

    assert 0.9 < roc_auc(labels, scores) < 1.0


@exercise_7
def test_the_evaluation_script_reports_the_area(csv_file, tmp_path):
    run_dir = scored_run(csv_file, tmp_path)

    (evaluation,) = evaluate.main([str(run_dir), "--roc-auc"])

    scores = load_scores(run_dir / "scores-validation.npz")
    assert evaluation["validation"]["roc_auc"] == roc_auc(scores.labels, scores.logits)
    written = json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))
    assert written["validation"]["roc_auc"] == evaluation["validation"]["roc_auc"]


# ------------------------------------------------------------------ exercise 8


class Recorder:
    """A statistic that remembers every sample it was handed and every number it returned."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float64)
        self.samples = []
        self.results = []

    def __call__(self, chosen):
        self.samples.append(np.array(chosen))
        self.results.append(float(self.values[chosen].mean()))
        return self.results[-1]


def normal_values(rows, seed=0):
    return np.random.default_rng(seed).normal(loc=5.0, scale=2.0, size=rows)


def interval_of_the_mean(values, rounds=1000, seed=0, level=0.95):
    return bootstrap_interval(
        lambda chosen: values[chosen].mean(),
        len(values),
        rounds=rounds,
        rng=np.random.default_rng(seed),
        level=level,
    )


@exercise_8
def test_the_interval_is_two_floats_the_lower_one_first():
    interval = interval_of_the_mean(normal_values(300))

    assert isinstance(interval, tuple) and len(interval) == 2
    low, high = interval
    assert type(low) is float and type(high) is float
    assert low < high


@exercise_8
def test_a_measurement_that_never_moves_has_an_interval_of_no_width():
    interval = bootstrap_interval(
        lambda chosen: 0.25, 500, rounds=200, rng=np.random.default_rng(0)
    )

    assert interval == (0.25, 0.25)


@exercise_8
def test_the_statistic_is_called_once_for_every_round():
    statistic = Recorder(normal_values(300))

    bootstrap_interval(statistic, 300, rounds=137, rng=np.random.default_rng(0))

    assert len(statistic.samples) == 137


@exercise_8
def test_every_sample_has_as_many_row_numbers_as_there_are_rows():
    statistic = Recorder(normal_values(300))

    bootstrap_interval(statistic, 300, rounds=50, rng=np.random.default_rng(0))

    for sample in statistic.samples:
        assert sample.shape == (300,)
        assert np.issubdtype(sample.dtype, np.integer)
        assert sample.min() >= 0 and sample.max() <= 299


@exercise_8
def test_rows_are_drawn_with_replacement():
    """Some rows come up more than once and others not at all: about 63% are in a sample."""
    statistic = Recorder(normal_values(2000))

    bootstrap_interval(statistic, 2000, rounds=50, rng=np.random.default_rng(0))

    share_present = [len(np.unique(sample)) / 2000 for sample in statistic.samples]
    assert max(share_present) < 0.68 and min(share_present) > 0.58
    assert np.mean(share_present) == pytest.approx(1 - np.exp(-1), abs=0.01)


@exercise_8
def test_every_row_can_be_drawn_and_every_round_draws_afresh():
    statistic = Recorder(normal_values(50))

    bootstrap_interval(statistic, 50, rounds=400, rng=np.random.default_rng(0))

    assert set(np.concatenate(statistic.samples).tolist()) == set(range(50))
    assert len({sample.tobytes() for sample in statistic.samples}) == 400


@exercise_8
def test_the_ends_are_quantiles_of_the_collected_results():
    statistic = Recorder(normal_values(300))

    low, high = bootstrap_interval(statistic, 300, rounds=400, rng=np.random.default_rng(0))

    # The middle 95%: from the 2.5% quantile to the 97.5% quantile.
    assert (low, high) == pytest.approx(tuple(np.quantile(statistic.results, [0.025, 0.975])))


@exercise_8
@pytest.mark.parametrize("level, quantiles", [(0.5, (0.25, 0.75)), (0.9, (0.05, 0.95))])
def test_the_level_says_how_much_of_the_middle_is_kept(level, quantiles):
    statistic = Recorder(normal_values(300))

    interval = bootstrap_interval(
        statistic, 300, rounds=400, rng=np.random.default_rng(0), level=level
    )

    assert interval == pytest.approx(tuple(np.quantile(statistic.results, quantiles)))


@exercise_8
def test_a_higher_level_gives_a_wider_interval():
    values = normal_values(300)

    half = interval_of_the_mean(values, level=0.5)
    most = interval_of_the_mean(values, level=0.95)
    nearly_all = interval_of_the_mean(values, level=0.99)

    assert nearly_all[0] < most[0] < half[0] < half[1] < most[1] < nearly_all[1]


@exercise_8
def test_one_round_gives_that_rounds_result_twice():
    statistic = Recorder(normal_values(300))

    low, high = bootstrap_interval(statistic, 300, rounds=1, rng=np.random.default_rng(0))

    assert low == high == pytest.approx(statistic.results[0])


@exercise_8
def test_the_given_generator_decides_the_samples():
    values = normal_values(300)

    assert interval_of_the_mean(values, seed=1) == interval_of_the_mean(values, seed=1)
    assert interval_of_the_mean(values, seed=1) != interval_of_the_mean(values, seed=2)


@exercise_8
def test_nothing_is_drawn_from_numpys_global_generator():
    values = normal_values(300)

    np.random.seed(1)
    first = interval_of_the_mean(values, seed=7)
    np.random.seed(2)
    second = interval_of_the_mean(values, seed=7)

    assert first == second


@exercise_8
def test_the_interval_of_a_mean_is_the_one_statistics_predicts():
    """For a mean of many rows: the mean, plus and minus 1.96 standard errors."""
    values = normal_values(400, seed=3)
    standard_error = values.std() / np.sqrt(400)

    low, high = interval_of_the_mean(values, rounds=4000)

    assert low == pytest.approx(values.mean() - 1.96 * standard_error, abs=0.15 * standard_error)
    assert high == pytest.approx(values.mean() + 1.96 * standard_error, abs=0.15 * standard_error)


@exercise_8
def test_a_hundred_times_the_rows_gives_about_a_tenth_of_the_width():
    few = interval_of_the_mean(normal_values(100, seed=4))
    many = interval_of_the_mean(normal_values(10_000, seed=4))

    ratio = (few[1] - few[0]) / (many[1] - many[0])
    assert 7 < ratio < 14


@exercise_8
def test_one_sample_can_index_two_arrays_so_two_models_are_compared_on_the_same_rows():
    """Each row's second value is its first plus one, so the difference of the means is always 1.

    Two separate samples, one per array, would make the difference move.
    """
    first = normal_values(200, seed=5)
    second = first + 1.0

    low, high = bootstrap_interval(
        lambda chosen: second[chosen].mean() - first[chosen].mean(),
        200,
        rounds=300,
        rng=np.random.default_rng(0),
    )

    assert low == pytest.approx(1.0, abs=1e-12) and high == pytest.approx(1.0, abs=1e-12)


@exercise_8
def test_an_interval_around_an_average_precision():
    labels, scores = ranking(seed=7, rows=3000, fraud_rate=0.05)
    measured = average_precision(labels, scores)

    low, high = bootstrap_interval(
        lambda chosen: average_precision(labels[chosen], scores[chosen]),
        3000,
        rounds=300,
        rng=np.random.default_rng(0),
    )

    assert 0 < low < measured < high < 1
    assert high - low < 0.3


@exercise_8
def test_the_evaluation_script_reports_the_interval(csv_file, tmp_path):
    run_dir = scored_run(csv_file, tmp_path)

    (evaluation,) = evaluate.main([str(run_dir), "--bootstrap", "200", "--seed", "3"])

    result = evaluation["validation"]
    scores = load_scores(run_dir / "scores-validation.npz")
    expected = bootstrap_interval(
        lambda chosen: average_precision(scores.labels[chosen], scores.logits[chosen]),
        scores.rows,
        rounds=200,
        rng=np.random.default_rng(3),
    )
    assert result["average_precision_interval"] == list(expected)
    low, high = expected
    assert low <= result["average_precision"] <= high
