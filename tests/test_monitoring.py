"""The count of what a service has given out, kept beside the validation part's.

`population_stability_index` is an exercise. These tests replace it with a
stand-in that only shows what it was called with, so they hold the code
around the exercise whether or not it is written. The stand-in is not a
solution.

These tests need neither PyTorch, nor a web framework, nor the dataset.
"""

import json

import numpy as np
import pytest

from fraudnet import evaluate, monitoring, score_engine, train_engine
from fraudnet.evaluation import BANDS, load_scores
from fraudnet.monitoring import ScoreMonitor

# One probability in each band but the first and the last, which get two:
# the lowest and the highest value a probability can take are among them.
ONE_OF_EACH = [0.0, 0.0005, 0.001, 0.05, 0.3, 0.7, 0.95, 1.0]


@pytest.fixture
def stand_in(monkeypatch):
    """Replaces the exercise and records each call: the two sets of counts it was given."""
    calls = []

    def recorded(reference, observed, floor=1e-4):
        calls.append((np.array(reference), np.array(observed)))
        return 0.125 * len(calls)

    monkeypatch.setattr(monitoring, "population_stability_index", recorded)
    return calls


def test_the_bands_are_those_of_the_reliability_table():
    assert BANDS == (0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0)


def test_each_probability_is_counted_in_its_band(stand_in):
    monitor = ScoreMonitor([400, 300, 150, 100, 40, 10])

    monitor.record(ONE_OF_EACH)
    report = monitor.report()

    assert report["reference_rows"] == 1000 and report["served_rows"] == 8
    assert [(band["low"], band["high"]) for band in report["bands"]] == list(
        zip(BANDS[:-1], BANDS[1:], strict=True)
    )
    # A band holds low <= probability < high, and the last one also holds exactly 1.
    assert [band["served_share"] for band in report["bands"]] == [
        0.25,
        0.125,
        0.125,
        0.125,
        0.125,
        0.25,
    ]
    assert [band["reference_share"] for band in report["bands"]] == [
        0.4,
        0.3,
        0.15,
        0.1,
        0.04,
        0.01,
    ]


def test_the_index_compares_the_reference_counts_with_the_counts_served(stand_in):
    monitor = ScoreMonitor([400, 300, 150, 100, 40, 10])
    monitor.record(ONE_OF_EACH)

    report = monitor.report()

    assert len(stand_in) == 1
    reference, served = stand_in[0]
    assert reference.tolist() == [400, 300, 150, 100, 40, 10]
    assert served.tolist() == [2, 1, 1, 1, 1, 2]
    assert report["population_stability_index"] == 0.125
    assert type(report["population_stability_index"]) is float


def test_the_counts_add_up_over_requests(stand_in):
    monitor = ScoreMonitor([400, 300, 150, 100, 40, 10])

    monitor.record([0.0002, 0.0003])
    monitor.record(np.array([[0.2], [0.95]]))  # any shape: one probability per row
    monitor.record([0.0004])
    report = monitor.report()

    assert report["served_rows"] == 5
    assert stand_in[-1][1].tolist() == [3, 0, 0, 1, 0, 1]
    assert [band["served_share"] for band in report["bands"]] == [0.6, 0.0, 0.0, 0.2, 0.0, 0.2]


def test_before_anything_is_scored_there_is_nothing_to_compare(stand_in):
    monitor = ScoreMonitor([400, 300, 150, 100, 40, 10])

    report = monitor.report()

    assert report["served_rows"] == 0
    assert report["population_stability_index"] is None
    assert [band["served_share"] for band in report["bands"]] == [None] * 6
    assert stand_in == []  # the index is not asked for, so a division by zero cannot happen
    json.dumps(report, allow_nan=False)  # the report is plain JSON at every stage


def test_reading_the_report_does_not_change_the_counts(stand_in):
    monitor = ScoreMonitor([400, 300, 150, 100, 40, 10])
    monitor.record(ONE_OF_EACH)

    first, second = monitor.report(), monitor.report()

    assert first["bands"] == second["bands"] and second["served_rows"] == 8


@pytest.mark.parametrize("probability", [-0.01, 1.01, float("nan")])
def test_a_value_that_is_not_a_probability_is_refused_and_not_counted(stand_in, probability):
    monitor = ScoreMonitor([400, 300, 150, 100, 40, 10])

    with pytest.raises(ValueError):
        monitor.record([0.5, probability])

    assert monitor.report()["served_rows"] == 0


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ([400, 300, 150, 100, 40], "one count for each of the 6 bands"),
        ([400, 300, 150, 100, 40, 10, 5], "one count for each of the 6 bands"),
        ([400, 300, 150, 100, 40, -1], "cannot be negative"),
        ([0, 0, 0, 0, 0, 0], "cannot all be zero"),
    ],
)
def test_a_reference_that_cannot_be_compared_with_is_refused(reference, message):
    with pytest.raises(ValueError, match=message):
        ScoreMonitor(reference)


# ------------------------------------------- the reference from a real evaluation


@pytest.fixture
def evaluated_run(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train_engine.main(
        ["--data", str(path), "--run-dir", str(run_dir), "--epochs", "30", "--lr", "0.01"]
    )
    score_engine.main(["--run-dir", str(run_dir)])
    evaluate.main([str(run_dir)])
    return run_dir


def test_the_reference_is_the_validation_part_after_the_correction(evaluated_run, stand_in):
    evaluation = json.loads((evaluated_run / "evaluation.json").read_text(encoding="utf-8"))
    saved = load_scores(evaluated_run / "scores-validation.npz")
    calibration = evaluation["choices"]["calibration"]
    corrected = 1.0 / (
        1.0 + np.exp(-(calibration["slope"] * saved.logits + calibration["intercept"]))
    )

    monitor = ScoreMonitor.from_validation(evaluation["validation"])
    monitor.record(corrected)
    report = monitor.report()

    # Counted here band by band, with plain comparisons.
    expected = [
        int(((corrected >= low) & (corrected < high)).sum())
        for low, high in zip(BANDS[:-1], BANDS[1:], strict=True)
    ]
    expected[-1] += int((corrected == 1.0).sum())
    reference, served = stand_in[0]
    assert reference.tolist() == expected
    assert sum(expected) == saved.rows == report["reference_rows"]
    assert sum(count > 0 for count in expected) >= 3  # the rows are spread over several bands
    # The same rows, scored again, are spread exactly as the reference is.
    assert served.tolist() == expected
    # The raw probabilities are spread differently, so it matters which were taken.
    raw = [band["rows"] for band in evaluation["validation"]["calibration"]["as_scored"]["bands"]]
    assert raw != expected


def test_an_evaluation_that_used_other_bands_is_refused(evaluated_run):
    evaluation = json.loads((evaluated_run / "evaluation.json").read_text(encoding="utf-8"))
    validation = evaluation["validation"]
    validation["calibration"]["corrected"]["bands"][1]["high"] = 0.02
    validation["calibration"]["corrected"]["bands"][2]["low"] = 0.02

    with pytest.raises(ValueError, match="but this code now uses"):
        ScoreMonitor.from_validation(validation)
