"""The evaluation script, end to end, on runs of the engine's network."""

import json

import numpy as np
import pytest

from fraudnet import evaluate, score_engine, train_engine
from fraudnet.data.creditcard import sha256_of
from fraudnet.evaluation import Choices, Costs, Scores, choose, load_scores, measure, save_scores
from fraudnet.evaluation import report as report_module
from fraudnet.metrics import average_precision, count_outcomes
from fraudnet.scoring import openings_log, read_openings


def train(csv_path, run_dir, *extra):
    train_engine.main(["--data", str(csv_path), "--run-dir", str(run_dir), "--epochs", "3", *extra])


def score(run_dir, part="validation"):
    return load_scores(score_engine.main(["--run-dir", str(run_dir), "--part", part]))


def read(run_dir, name="evaluation.json"):
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


@pytest.fixture
def scored_run(csv_file, tmp_path):
    """A trained run whose validation part is scored. Returns its folder and the data file."""
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train(path, run_dir)
    score(run_dir)
    return run_dir, path


@pytest.fixture
def frozen_run(scored_run):
    """A run that is evaluated on validation and scored on the test part: its choices are frozen."""
    run_dir, path = scored_run
    evaluate.main([str(run_dir), "--false-alarm-cost", "3", "--missed-fraud-fee", "7"])
    score(run_dir, "test")
    return run_dir, path


# ------------------------------------------------------- the validation part


def test_an_evaluation_is_the_choices_and_the_measurements_of_the_validation_scores(scored_run):
    run_dir, _ = scored_run

    (returned,) = evaluate.main([str(run_dir)])

    written = read(run_dir)
    assert returned == written
    scores = load_scores(run_dir / "scores-validation.npz")
    choices = choose(scores, Costs())
    assert written["choices"] == choices.to_json()
    assert written["validation"] == measure(scores, choices)
    assert written["validation"]["average_precision"] == average_precision(
        scores.labels, scores.logits
    )
    assert sorted(written) == ["choices", "model", "settings", "validation"]


def test_an_evaluation_names_its_model(scored_run):
    run_dir, _ = scored_run

    evaluate.main([str(run_dir)])

    model = read(run_dir)["model"]
    assert model["file"] == "model.npz"
    assert model["sha256"] == sha256_of(run_dir / "model.npz")
    assert model["implementation"] == {"name": "engine", "precision": "float64"}


def test_the_default_settings(scored_run):
    run_dir, _ = scored_run

    evaluate.main([str(run_dir)])

    written = read(run_dir)
    assert written["choices"]["costs"] == {"false_alarm": 10.0, "missed_fraud_fee": 20.0}
    assert written["settings"] == {"roc_auc": False, "bootstrap": 0, "seed": 0, "baseline": None}


def test_the_two_assumed_costs_can_be_set_and_decide_the_cut(scored_run):
    run_dir, _ = scored_run
    scores = load_scores(run_dir / "scores-validation.npz")

    evaluate.main([str(run_dir), "--false-alarm-cost", "0.5", "--missed-fraud-fee", "300"])
    cheap_alarms = read(run_dir)
    evaluate.main([str(run_dir), "--false-alarm-cost", "500", "--missed-fraud-fee", "0"])
    dear_alarms = read(run_dir)

    assert cheap_alarms["choices"]["costs"] == {"false_alarm": 0.5, "missed_fraud_fee": 300.0}
    assert cheap_alarms["choices"] == choose(scores, Costs(0.5, 300.0)).to_json()
    assert cheap_alarms["choices"]["cut"]["logit"] < dear_alarms["choices"]["cut"]["logit"]


def test_a_cost_of_zero_is_a_setting_and_not_a_request_for_the_default(scored_run):
    run_dir, _ = scored_run

    evaluate.main([str(run_dir), "--false-alarm-cost", "0", "--missed-fraud-fee", "0"])

    assert read(run_dir)["choices"]["costs"] == {"false_alarm": 0.0, "missed_fraud_fee": 0.0}


def test_evaluating_again_replaces_the_evaluation_while_the_test_part_is_unscored(scored_run):
    run_dir, _ = scored_run

    evaluate.main([str(run_dir)])
    evaluate.main([str(run_dir), "--false-alarm-cost", "2"])

    assert read(run_dir)["choices"]["costs"]["false_alarm"] == 2.0
    assert [file.name for file in run_dir.glob("*.partial")] == []


def test_a_run_that_is_not_scored_is_refused_with_the_command_that_scores_it(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train(path, run_dir)

    with pytest.raises(SystemExit, match="Score the validation part first.*fraudnet.score_engine"):
        evaluate.main([str(run_dir)])
    assert not (run_dir / "evaluation.json").exists()


def test_scores_of_a_model_that_has_been_replaced_are_refused(scored_run):
    run_dir, path = scored_run
    train(path, run_dir, "--seed", "1")  # trained again; the scores are the old model's

    with pytest.raises(SystemExit, match="scores of another model"):
        evaluate.main([str(run_dir)])
    assert not (run_dir / "evaluation.json").exists()


def test_a_scores_file_under_the_wrong_name_is_refused(scored_run):
    run_dir, _ = scored_run
    validation = load_scores(run_dir / "scores-validation.npz")
    as_test = Scores(
        "test", validation.logits, validation.labels, validation.amounts, validation.model_sha256
    )
    save_scores(run_dir / "scores-validation.npz", as_test)

    with pytest.raises(SystemExit, match="scores of the test part, not of the validation part"):
        evaluate.main([str(run_dir)])


def test_several_runs_are_evaluated_in_one_call(scored_run, tmp_path):
    run_dir, path = scored_run
    linear = tmp_path / "linear"
    train(path, linear, "--hidden")
    score(linear)

    first, second = evaluate.main([str(run_dir), str(linear)])

    assert first["model"]["sha256"] == sha256_of(run_dir / "model.npz")
    assert second["model"]["sha256"] == sha256_of(linear / "model.npz")
    assert read(linear) == second


# -------------------------------------------------------------- the report


def test_the_report_prints_the_figures_it_wrote(scored_run, capsys):
    run_dir, _ = scored_run

    (evaluation,) = evaluate.main([str(run_dir)])

    printed = capsys.readouterr().out
    result = evaluation["validation"]
    assert f"{run_dir}: engine, validation part, {result['rows']:,} rows" in printed
    assert f"average precision  {result['average_precision']:.4f}" in printed
    assert f"cheapest cut ({evaluation['choices']['cut']['probability']:.4f} or more)" in printed
    assert f"{result['decisions']['flag_nothing']['cost']:,.2f}" in printed
    assert "Costs are assumptions: 10 for a false alarm" in printed
    assert "and the amount plus 20 for a missed fraud" in printed
    assert "Summary" not in printed  # one run: nothing to set side by side


def lines_of(printed):
    return [line.split() for line in printed.splitlines()]


def row(printed, *start):
    """The words of the first printed line that begins with the words given."""
    for words in lines_of(printed):
        if words[: len(start)] == list(start):
            return words
    raise AssertionError(f"no printed line starts with {start}")


@pytest.fixture
def well_trained_run(csv_file, tmp_path):
    """A run trained long enough to find the planted frauds, so that its decisions differ."""
    path, _ = csv_file
    run_dir = tmp_path / "well-trained"
    train(path, run_dir, "--epochs", "30", "--lr", "0.01")
    score(run_dir)
    return run_dir


def test_every_decision_is_printed_with_its_own_figures_in_the_stated_columns(
    well_trained_run, capsys
):
    run_dir = well_trained_run

    (evaluation,) = evaluate.main([str(run_dir)])

    printed = capsys.readouterr().out
    assert row(printed, "Decisions") == [
        "Decisions",
        "caught",
        "false",
        "alarms",
        "precision",
        "recall",
        "cost",
    ]
    starts = {
        "flag_nothing": ("flag", "nothing"),
        "probability_0.5": ("probability", "0.5", "or", "more"),
        "cheapest_cut": ("cheapest", "cut"),
        "expected_cost_rule": ("expected-cost", "rule"),
    }
    decisions = evaluation["validation"]["decisions"]
    seen = set()
    for key, start in starts.items():
        decision = decisions[key]
        precision = "-" if decision["precision"] is None else f"{decision['precision']:.3f}"
        figures = [
            str(decision["true_positives"]),
            f"{decision['false_positives']:,}",
            precision,
            f"{decision['recall']:.3f}",
            f"{decision['cost']:,.2f}",
        ]
        assert row(printed, *start)[-5:] == figures, key
        seen.add(tuple(figures))
    assert len(seen) == 4  # the four rows differ, so a mix-up of rows or columns would show
    assert (
        decisions["cheapest_cut"]["true_positives"] != decisions["cheapest_cut"]["false_positives"]
    )


def test_calibration_is_printed_as_scored_and_as_corrected_each_under_its_own_name(
    scored_run, capsys
):
    run_dir, _ = scored_run

    (evaluation,) = evaluate.main([str(run_dir)])

    printed = capsys.readouterr().out
    calibration = evaluation["validation"]["calibration"]
    raw, corrected = calibration["as_scored"], calibration["corrected"]
    assert raw["log_loss"] != corrected["log_loss"]
    totals = [
        words for words in lines_of(printed) if words[:1] == ["as"] or words[:1] == ["corrected"]
    ]
    # Four such lines: the two totals, then the two headings of the tables.
    assert totals[0][:4] == [
        "as",
        "scored",
        f"{raw['expected_frauds']:.1f}",
        f"{raw['log_loss']:.5f}",
    ]
    assert totals[1][:3] == [
        "corrected",
        f"{corrected['expected_frauds']:.1f}",
        f"{corrected['log_loss']:.5f}",
    ]
    assert totals[2:] == [["as", "scored"], ["corrected"]]
    fitted = evaluation["choices"]["calibration"]
    slope, intercept = f"{fitted['slope']:.3f}", f"{fitted['intercept']:+.3f}"
    assert slope != intercept.lstrip("+-")  # or the line below could not tell the two apart
    assert f"slope {slope}, intercept {intercept}, fitted on the validation part" in printed

    def table_after(heading):
        lines = lines_of(printed)
        start = lines.index(heading) + 2  # the heading, then the column names
        return lines[start : start + len(raw["bands"])]

    for heading, version in ((["as", "scored"], raw), (["corrected"], corrected)):
        for words, band in zip(table_after(heading), version["bands"], strict=True):
            mean = "-" if band["mean_probability"] is None else f"{band['mean_probability']:.5f}"
            rate = "-" if band["fraud_rate"] is None else f"{band['fraud_rate']:.5f}"
            assert words[-4:] == [f"{band['rows']:,}", str(band["frauds"]), mean, rate]
    assert table_after(["as", "scored"]) != table_after(["corrected"])


def test_an_interval_is_printed_from_its_lower_end_to_its_higher(scored_run, monkeypatch, capsys):
    run_dir, _ = scored_run
    monkeypatch.setattr(report_module, "bootstrap_interval", lambda *a, **k: (0.125, 0.875))

    evaluate.main([str(run_dir), "--bootstrap", "10"])

    assert "95% interval       0.1250 to 0.8750   from 10 resamples" in capsys.readouterr().out


def test_the_summary_gives_each_run_its_own_figures_in_the_stated_columns(
    scored_run, tmp_path, capsys
):
    run_dir, path = scored_run
    linear = tmp_path / "linear"
    train(path, linear, "--hidden")
    score(linear)

    evaluations = evaluate.main([str(run_dir), str(linear)])

    printed = capsys.readouterr().out
    summary = printed[printed.index("Summary, validation part") :]
    assert " ".join(row(summary, "run")) == (
        "run average precision cost at 0.5 cheapest cut expected-cost rule"
    )
    for folder, evaluation in zip((run_dir, linear), evaluations, strict=True):
        result = evaluation["validation"]
        decisions = result["decisions"]
        costs = [
            decisions[key]["cost"]
            for key in ("probability_0.5", "cheapest_cut", "expected_cost_rule")
        ]
        assert len(set(costs)) == 3
        assert row(summary, str(folder)) == [
            str(folder),
            f"{result['average_precision']:.4f}",
            *(f"{cost:,.2f}" for cost in costs),
        ]


def test_several_runs_get_a_summary(scored_run, tmp_path, capsys):
    run_dir, path = scored_run
    linear = tmp_path / "linear"
    train(path, linear, "--hidden")
    score(linear)

    evaluate.main([str(run_dir), str(linear)])

    printed = capsys.readouterr().out
    summary = printed[printed.index("Summary, validation part") :]
    assert str(run_dir) in summary and str(linear) in summary


# ------------------------------------------------------- the frozen choices


def test_once_the_test_part_is_scored_the_choices_cannot_be_made_again(frozen_run):
    run_dir, _ = frozen_run
    before = (run_dir / "evaluation.json").read_bytes()

    with pytest.raises(
        SystemExit, match="the choices made for it on the validation part are frozen"
    ):
        evaluate.main([str(run_dir), "--false-alarm-cost", "99"])

    assert (run_dir / "evaluation.json").read_bytes() == before


def test_a_model_scored_on_the_test_part_is_frozen_in_every_folder(frozen_run, tmp_path):
    """Training repeats exactly from a seed, so the same model can be made in a second folder.

    Its test result is known from the first folder. Choosing for it again in
    the second would be choosing with the test part in view.
    """
    run_dir, path = frozen_run
    twin = tmp_path / "twin"
    train(path, twin)  # the same seed and data: the same model
    score(twin)
    assert sha256_of(twin / "model.npz") == sha256_of(run_dir / "model.npz")

    with pytest.raises(SystemExit, match=r"scored with this model \(from .*run, on 20"):
        evaluate.main([str(twin), "--false-alarm-cost", "1"])

    assert not (twin / "evaluation.json").exists()


def test_a_model_that_comes_back_to_its_folder_is_still_frozen(frozen_run):
    """Seed 0 is taken to its test result, seed 1 replaces it, and seed 0 is trained again."""
    run_dir, path = frozen_run
    train(path, run_dir, "--seed", "1")
    score(run_dir)
    evaluate.main([str(run_dir)])
    score(run_dir, "test")  # the folder's test scores now belong to seed 1
    train(path, run_dir)  # seed 0 again
    score(run_dir)
    before = (run_dir / "evaluation.json").read_bytes()

    with pytest.raises(SystemExit, match="the test part has been scored with this model"):
        evaluate.main([str(run_dir), "--false-alarm-cost", "1"])

    assert (run_dir / "evaluation.json").read_bytes() == before


def test_test_scores_in_the_folder_freeze_the_choices_when_the_log_is_lost(frozen_run):
    run_dir, path = frozen_run
    openings_log(path).unlink()
    assert read_openings(path) == []

    with pytest.raises(SystemExit, match="the test part has been scored with this model"):
        evaluate.main([str(run_dir), "--false-alarm-cost", "1"])


def test_test_scores_in_the_folder_freeze_the_choices_when_the_data_file_is_gone(frozen_run):
    run_dir, path = frozen_run
    openings_log(path).unlink()
    path.unlink()

    with pytest.raises(SystemExit, match="the test part has been scored with this model"):
        evaluate.main([str(run_dir), "--false-alarm-cost", "1"])


def test_a_run_whose_data_file_is_not_found_is_not_evaluated(scored_run, tmp_path):
    """The log of test-part scorings is kept beside the data file. No file, no way to check it."""
    run_dir, path = scored_run
    path.rename(tmp_path / "moved.csv")

    with pytest.raises(SystemExit, match="is not found from here, so the log"):
        evaluate.main([str(run_dir)])

    assert not (run_dir / "evaluation.json").exists()


def test_the_frozen_choices_are_not_remade_by_running_from_another_folder(
    csv_file, tmp_path, monkeypatch
):
    """A relative data path leads to the log only from the folder the run was trained in.

    From anywhere else the log is not found, and that must not read as "never scored".
    """
    path, _ = csv_file
    monkeypatch.chdir(tmp_path)
    train(path.name, "runs/first")  # the data file is named by a relative path
    score("runs/first")
    evaluate.main(["runs/first"])
    score("runs/first", "test")
    train(path.name, "runs/twin")  # the same seed and data: the same model
    score("runs/twin")

    monkeypatch.chdir(tmp_path / "runs")
    with pytest.raises(SystemExit, match="is not found from here, so the log"):
        evaluate.main(["twin", "--false-alarm-cost", "1"])
    assert not (tmp_path / "runs" / "twin" / "evaluation.json").exists()

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="the test part has been scored with this model"):
        evaluate.main(["runs/twin", "--false-alarm-cost", "1"])
    assert not (tmp_path / "runs" / "twin" / "evaluation.json").exists()


def test_a_model_trained_again_can_be_evaluated_again(frozen_run):
    """The test scores in the folder belong to the old model and freeze nothing for the new one."""
    run_dir, path = frozen_run
    train(path, run_dir, "--seed", "1")
    score(run_dir)

    evaluate.main([str(run_dir)])

    assert read(run_dir)["model"]["sha256"] == sha256_of(run_dir / "model.npz")


# ------------------------------------------------------------ the test part


def test_the_test_part_is_measured_with_the_frozen_choices(frozen_run):
    run_dir, _ = frozen_run
    frozen = (run_dir / "evaluation.json").read_bytes()

    (returned,) = evaluate.main([str(run_dir), "--test"])

    written = read(run_dir, "evaluation-test.json")
    validation = read(run_dir)
    assert returned == written
    assert sorted(written) == ["choices", "model", "settings", "test"]
    assert written["choices"] == validation["choices"]
    assert written["choices"]["costs"] == {"false_alarm": 3.0, "missed_fraud_fee": 7.0}
    assert written["model"] == validation["model"]
    test_scores = load_scores(run_dir / "scores-test.npz")
    assert written["test"] == measure(test_scores, Choices.from_json(validation["choices"]))
    assert (run_dir / "evaluation.json").read_bytes() == frozen  # read, and left as it was


def test_nothing_is_chosen_on_the_test_part(frozen_run):
    """Whatever the test scores are, the cut and the calibration stay the validation part's."""
    run_dir, _ = frozen_run
    validation = read(run_dir)
    test_scores = load_scores(run_dir / "scores-test.npz")
    # The same model's scores, shifted a long way: any cut chosen on them would be another one.
    shifted = Scores(
        "test",
        test_scores.logits + 3.0,
        test_scores.labels,
        test_scores.amounts,
        test_scores.model_sha256,
    )
    save_scores(run_dir / "scores-test.npz", shifted)

    (written,) = evaluate.main([str(run_dir), "--test"])

    assert written["choices"] == validation["choices"]
    cut = validation["choices"]["cut"]["logit"]
    at_cut = written["test"]["decisions"]["cheapest_cut"]
    counts = count_outcomes(shifted.labels, shifted.logits >= cut)
    assert at_cut["true_positives"] == counts.true_positives
    assert at_cut["false_positives"] == counts.false_positives
    assert (
        choose(
            Scores("validation", shifted.logits, shifted.labels, shifted.amounts, "x"),
            Costs(3.0, 7.0),
        ).to_json()
        != validation["choices"]
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--false-alarm-cost", "1"],
        ["--missed-fraud-fee", "0"],
        ["--roc-auc"],
        ["--bootstrap", "0"],
        ["--seed", "0"],
        ["--baseline", "somewhere"],
    ],
)
def test_the_test_part_is_measured_with_no_setting_of_its_own(frozen_run, flags, capsys):
    run_dir, _ = frozen_run

    with pytest.raises(SystemExit) as refusal:
        evaluate.main([str(run_dir), "--test", *flags])

    assert refusal.value.code == 2
    assert f"--test takes no other flag, but got {flags[0]}" in capsys.readouterr().err
    assert not (run_dir / "evaluation-test.json").exists()


def test_the_test_part_needs_test_scores(scored_run):
    run_dir, _ = scored_run
    evaluate.main([str(run_dir)])

    with pytest.raises(SystemExit, match="Score the test part first.*score_engine.*--part test"):
        evaluate.main([str(run_dir), "--test"])


def test_the_test_part_needs_the_frozen_choices(frozen_run):
    run_dir, _ = frozen_run
    (run_dir / "evaluation.json").unlink()

    with pytest.raises(SystemExit, match="no frozen choices to measure with"):
        evaluate.main([str(run_dir), "--test"])
    assert not (run_dir / "evaluation-test.json").exists()


def test_frozen_choices_of_another_model_are_refused(frozen_run):
    run_dir, _ = frozen_run
    evaluation = read(run_dir)
    evaluation["model"]["sha256"] = "0" * 64
    (run_dir / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")

    with pytest.raises(SystemExit, match="written for another model"):
        evaluate.main([str(run_dir), "--test"])


def test_test_scores_of_a_model_that_has_been_replaced_are_refused(frozen_run):
    run_dir, path = frozen_run
    train(path, run_dir, "--seed", "1")

    with pytest.raises(SystemExit, match="scores of another model"):
        evaluate.main([str(run_dir), "--test"])


# ------------------------------------------------------------- the baseline


@pytest.fixture
def two_runs(scored_run, tmp_path):
    """The run and a linear one to compare it with, both scored on validation."""
    run_dir, path = scored_run
    linear = tmp_path / "linear"
    train(path, linear, "--hidden")
    score(linear)
    return run_dir, linear, path


def test_every_run_is_compared_with_the_baseline_except_the_baseline_itself(two_runs):
    run_dir, linear, _ = two_runs

    ours, theirs = evaluate.main([str(run_dir), str(linear), "--baseline", str(linear)])

    comparison = ours["validation"]["against_baseline"]
    assert comparison["model_sha256"] == sha256_of(linear / "model.npz")
    assert comparison["average_precision"] == theirs["validation"]["average_precision"]
    assert comparison["difference"] == (
        ours["validation"]["average_precision"] - theirs["validation"]["average_precision"]
    )
    assert ours["settings"]["baseline"] == str(linear)
    assert "against_baseline" not in theirs["validation"]
    assert theirs["settings"]["baseline"] is None


def test_a_baseline_that_is_not_scored_is_refused(scored_run, csv_file, tmp_path):
    run_dir, path = scored_run
    unscored = tmp_path / "unscored"
    train(path, unscored, "--hidden")

    with pytest.raises(SystemExit, match="unscored.*Score the validation part first"):
        evaluate.main([str(run_dir), "--baseline", str(unscored)])


def test_the_test_part_is_compared_with_the_same_baseline(two_runs):
    run_dir, linear, _ = two_runs
    evaluate.main([str(run_dir), str(linear), "--baseline", str(linear)])
    score(run_dir, "test")
    score(linear, "test")

    ours, theirs = evaluate.main([str(run_dir), str(linear), "--test"])

    comparison = ours["test"]["against_baseline"]
    assert comparison["model_sha256"] == sha256_of(linear / "model.npz")
    assert comparison["average_precision"] == theirs["test"]["average_precision"]
    assert comparison["difference"] == pytest.approx(
        ours["test"]["average_precision"] - theirs["test"]["average_precision"]
    )
    assert "against_baseline" not in theirs["test"]


def test_a_baseline_that_was_trained_again_is_refused_on_the_test_part(two_runs):
    run_dir, linear, path = two_runs
    evaluate.main([str(run_dir), str(linear), "--baseline", str(linear)])
    score(run_dir, "test")
    # The baseline is trained, scored and evaluated afresh, all the way to its test scores.
    train(path, linear, "--hidden", "--seed", "1")
    score(linear)
    evaluate.main([str(linear)])
    score(linear, "test")

    with pytest.raises(SystemExit, match="no longer the model this run was compared with"):
        evaluate.main([str(run_dir), "--test"])


# ------------------------------- the exercises, switched on, with stand-ins


def stand_in_roc_auc(labels, logits):
    """Not the area under the ROC curve: a number that depends on the rows, to follow it by."""
    return float(np.mean(logits[labels == 1.0]))


def stand_in_bootstrap(statistic, rows, *, rounds, rng, level=0.95):
    """Not a bootstrap: the measure on all rows, and numbers that show what was passed in."""
    whole = statistic(np.arange(rows))
    return whole - rounds, whole + float(rng.integers(0, 1_000_000))


def test_the_switches_for_the_two_exercises_reach_the_report(scored_run, monkeypatch, capsys):
    run_dir, _ = scored_run
    monkeypatch.setattr(report_module, "roc_auc", stand_in_roc_auc)
    monkeypatch.setattr(report_module, "bootstrap_interval", stand_in_bootstrap)
    scores = load_scores(run_dir / "scores-validation.npz")

    (evaluation,) = evaluate.main([str(run_dir), "--roc-auc", "--bootstrap", "40", "--seed", "5"])

    result = evaluation["validation"]
    ap = result["average_precision"]
    assert evaluation["settings"] == {"roc_auc": True, "bootstrap": 40, "seed": 5, "baseline": None}
    assert result["roc_auc"] == stand_in_roc_auc(scores.labels, scores.logits)
    assert result["average_precision_interval"] == [
        ap - 40,
        ap + float(np.random.default_rng(5).integers(0, 1_000_000)),
    ]
    printed = capsys.readouterr().out
    assert f"area under ROC     {result['roc_auc']:.4f}" in printed
    assert "from 40 resamples" in printed


def test_the_test_part_is_measured_with_the_switches_the_validation_part_was(
    scored_run, monkeypatch
):
    run_dir, _ = scored_run
    monkeypatch.setattr(report_module, "roc_auc", stand_in_roc_auc)
    monkeypatch.setattr(report_module, "bootstrap_interval", stand_in_bootstrap)
    evaluate.main([str(run_dir), "--roc-auc", "--bootstrap", "40", "--seed", "5"])
    test_scores = score(run_dir, "test")

    (evaluation,) = evaluate.main([str(run_dir), "--test"])

    result = evaluation["test"]
    assert evaluation["settings"] == read(run_dir)["settings"]
    assert result["roc_auc"] == stand_in_roc_auc(test_scores.labels, test_scores.logits)
    assert result["average_precision_interval"] == [
        result["average_precision"] - 40,
        result["average_precision"] + float(np.random.default_rng(5).integers(0, 1_000_000)),
    ]


def test_the_difference_from_the_baseline_gets_an_interval_too(two_runs, monkeypatch, capsys):
    run_dir, linear, _ = two_runs
    monkeypatch.setattr(report_module, "bootstrap_interval", stand_in_bootstrap)

    ours, _ = evaluate.main(
        [str(run_dir), str(linear), "--baseline", str(linear), "--bootstrap", "40"]
    )

    comparison = ours["validation"]["against_baseline"]
    low, high = comparison["difference_interval"]
    assert low == pytest.approx(comparison["difference"] - 40)
    assert high > comparison["difference"]
    printed = capsys.readouterr().out
    assert f"against baseline   {comparison['difference']:+.4f}" in printed
    assert f"95% interval {low:+.4f} to {high:+.4f}" in printed  # the lower end first


def test_a_negative_number_of_resamples_is_refused(scored_run, capsys):
    run_dir, _ = scored_run

    with pytest.raises(SystemExit):
        evaluate.main([str(run_dir), "--bootstrap", "-1"])

    assert "--bootstrap cannot be negative" in capsys.readouterr().err
