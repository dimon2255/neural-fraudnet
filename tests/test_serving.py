"""The scoring core: a run folder in, scores and decisions for raw transactions out.

What these tests hold is that serving gives the answers that were measured.
The scores for the validation rows must be the ones in the scores file the
evaluation read, and the decisions the ones it counted. A service that
computed a model's inputs a little differently from training would fail here
and nowhere else: nothing breaks when that happens, the scores are just wrong.

These tests need neither PyTorch, nor a web framework, nor the dataset.
"""

import builtins
import dataclasses
import io
import json
import os
from pathlib import Path

import numpy as np
import pytest

from fraudnet import evaluate, score_engine, serving, train_engine
from fraudnet.data.pipeline import TEST_FROM, VALIDATION_FROM
from fraudnet.data.split import split_by_time
from fraudnet.evaluation import load_scores
from fraudnet.scoring import openings_log
from fraudnet.serving import Scorer


def train(csv_path, run_dir, *extra):
    """Train long enough to find the planted frauds, so that the decisions flag some rows."""
    train_engine.main(
        [
            "--data",
            str(csv_path),
            "--run-dir",
            str(run_dir),
            "--epochs",
            "30",
            "--lr",
            "0.01",
            *extra,
        ]
    )


def make_servable(csv_path, run_dir, *extra):
    """Train, score the validation part and evaluate it: everything a run needs to be served."""
    train(csv_path, run_dir, *extra)
    score_engine.main(["--run-dir", str(run_dir)])
    evaluate.main([str(run_dir)])
    return run_dir


def validation_rows(transactions):
    """The raw validation transactions, as a caller of the service would have them."""
    rows = split_by_time(transactions.seconds, VALIDATION_FROM, TEST_FROM).validation
    return transactions.components[rows], transactions.amount[rows], transactions.seconds[rows]


def read(run_dir, name="evaluation.json"):
    return json.loads((run_dir / name).read_text(encoding="utf-8"))


@pytest.fixture
def served_run(csv_file, tmp_path):
    """A run that can be served. Returns its folder, the data file and the transactions in it."""
    path, transactions = csv_file
    return make_servable(path, tmp_path / "run"), path, transactions


# --------------------------------------------- serving gives what was measured


def test_the_scores_served_are_the_scores_the_evaluation_read(served_run):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    saved = load_scores(run_dir / "scores-validation.npz")

    scored = Scorer.from_run(run_dir).score(components, amount)

    assert scored.rows == saved.rows > 100
    assert scored.logits.shape == (saved.rows,)
    assert saved.logits.std() > 0.5  # the scores do tell the rows apart
    # Not to the last digit: a matrix product can round differently when the
    # rows are multiplied in batches of another size.
    np.testing.assert_allclose(scored.logits, saved.logits, rtol=1e-9, atol=1e-12)


def test_the_probability_served_is_the_corrected_one(served_run):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    saved = load_scores(run_dir / "scores-validation.npz")
    calibration = read(run_dir)["choices"]["calibration"]

    scored = Scorer.from_run(run_dir).score(components, amount)

    corrected = calibration["slope"] * saved.logits + calibration["intercept"]
    np.testing.assert_allclose(scored.probabilities, 1.0 / (1.0 + np.exp(-corrected)), rtol=1e-9)
    # The correction does something here, so an uncorrected probability would not pass.
    uncorrected = 1.0 / (1.0 + np.exp(-saved.logits))
    assert np.abs(scored.probabilities - uncorrected).max() > 0.01


def test_the_decisions_served_are_the_decisions_that_were_measured(served_run):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    saved = load_scores(run_dir / "scores-validation.npz")
    evaluation = read(run_dir)
    choices, decisions = evaluation["choices"], evaluation["validation"]["decisions"]

    scored = Scorer.from_run(run_dir).score(components, amount)

    # Row by row, each rule worked out here from the saved scores and the saved choices.
    corrected = choices["calibration"]["slope"] * saved.logits + choices["calibration"]["intercept"]
    p = 1.0 / (1.0 + np.exp(-corrected))
    fee, alarm = choices["costs"]["missed_fraud_fee"], choices["costs"]["false_alarm"]
    by_rule = p * (saved.amounts + fee) > (1.0 - p) * alarm
    by_cut = saved.logits >= choices["cut"]["logit"]
    assert scored.flagged_by_cut.dtype == scored.flagged_by_expected_cost.dtype == bool
    assert scored.flagged_by_cut.tolist() == by_cut.tolist()
    assert scored.flagged_by_expected_cost.tolist() == by_rule.tolist()

    # And in total, the counts the evaluation wrote down.
    for name, flagged in (
        ("cheapest_cut", scored.flagged_by_cut),
        ("expected_cost_rule", scored.flagged_by_expected_cost),
    ):
        recorded = decisions[name]
        assert int(flagged.sum()) == recorded["true_positives"] + recorded["false_positives"]
        assert int(flagged[saved.labels == 1.0].sum()) == recorded["true_positives"]
        assert 0 < flagged.sum() < saved.rows  # the rule flags some rows and not all


def test_the_two_decisions_are_different_rules(served_run):
    """A large amount is flagged by the expected-cost rule on evidence the single cut ignores."""
    run_dir, _, transactions = served_run
    components, _, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)
    small = scorer.score(components, np.full(len(components), 1.0))
    quiet = np.flatnonzero(~small.flagged_by_cut & ~small.flagged_by_expected_cost)[:1]
    assert quiet.size == 1

    # The same row, sent again and again with a larger amount each time. The
    # amount is one of the model's inputs, so the score moves a little too.
    amounts = np.array([1.0, 1e3, 1e6, 1e9, 1e12])
    scored = scorer.score(np.repeat(components[quiet], len(amounts), axis=0), amounts)

    p = scored.probabilities
    costs = scorer.choices.costs
    by_rule = p * (amounts + costs.missed_fraud_fee) > (1.0 - p) * costs.false_alarm
    assert scored.flagged_by_expected_cost.tolist() == by_rule.tolist()
    assert scored.flagged_by_cut.tolist() == (scored.logits >= scorer.choices.cut).tolist()
    assert by_rule.any() and not by_rule.all()


def test_a_transaction_scores_the_same_alone_as_among_others(served_run):
    """Nothing is computed across the rows of a request: no mean, no scale, no rank."""
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)

    together = scorer.score(components[:40], amount[:40])
    alone = [scorer.score(components[i : i + 1], amount[i : i + 1]) for i in range(40)]

    np.testing.assert_allclose(
        np.concatenate([one.logits for one in alone]), together.logits, rtol=1e-9, atol=1e-12
    )
    assert together.logits.std() > 0.5
    # The decisions agree too, for every row.
    assert [bool(one.flagged_by_cut[0]) for one in alone] == together.flagged_by_cut.tolist()
    assert [bool(one.flagged_by_expected_cost[0]) for one in alone] == (
        together.flagged_by_expected_cost.tolist()
    )


def test_the_row_that_defines_the_cut_is_flagged_however_its_score_is_rounded(served_run):
    """The cut is the score of one validation row, and the evaluation counted that row as flagged.

    Scored again in a batch of another size, the row can come out one unit
    lower in the last digit. On the real runs it does: sent alone, the row of
    seed 0 scored 2.2e-16 below its own cut. It has to be flagged all the same.
    """
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)
    cut = scorer.choices.cut
    just_below, just_above = np.nextafter(cut, -np.inf), np.nextafter(cut, np.inf)
    clearly_below = cut - 1e-6 * max(1.0, abs(cut))
    assert just_below < cut < just_above
    rounded = dataclasses.replace(
        scorer,
        predict=lambda x: np.array([[just_below], [cut], [just_above], [clearly_below]]),
    )

    scored = rounded.score(components[:4], amount[:4])

    assert scored.flagged_by_cut.tolist() == [True, True, True, False]


def test_the_row_that_defines_the_cut_is_flagged_alone_and_among_others(served_run):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    saved = load_scores(run_dir / "scores-validation.npz")
    scorer = Scorer.from_run(run_dir)
    at_the_cut = np.flatnonzero(saved.logits == scorer.choices.cut)
    assert at_the_cut.size >= 1  # the cut is the score of a validation row

    for i in at_the_cut:
        assert scorer.score(components[i : i + 1], amount[i : i + 1]).flagged_by_cut[0]
        for size in (2, 7, 50):
            start = max(0, min(i, len(amount) - size))
            together = scorer.score(components[start : start + size], amount[start : start + size])
            assert together.flagged_by_cut[i - start]


def test_the_assumed_prices_are_the_ones_the_run_was_evaluated_with(csv_file, tmp_path):
    """Not the defaults: the two prices in the run's `evaluation.json` decide."""
    path, transactions = csv_file
    run_dir = tmp_path / "run"
    train(path, run_dir)
    score_engine.main(["--run-dir", str(run_dir)])
    evaluate.main([str(run_dir), "--false-alarm-cost", "300", "--missed-fraud-fee", "1"])
    components, amount, _ = validation_rows(transactions)
    recorded = read(run_dir)["validation"]["decisions"]

    scorer = Scorer.from_run(run_dir)
    scored = scorer.score(components, amount)

    assert (scorer.choices.costs.false_alarm, scorer.choices.costs.missed_fraud_fee) == (300.0, 1.0)
    p = scored.probabilities
    by_rule = p * (amount + 1.0) > (1.0 - p) * 300.0
    with_the_defaults = p * (amount + 20.0) > (1.0 - p) * 10.0
    assert scored.flagged_by_expected_cost.tolist() == by_rule.tolist()
    assert by_rule.tolist() != with_the_defaults.tolist()
    for name, flagged in (
        ("cheapest_cut", scored.flagged_by_cut),
        ("expected_cost_rule", scored.flagged_by_expected_cost),
    ):
        flagged_then = recorded[name]["true_positives"] + recorded[name]["false_positives"]
        assert int(flagged.sum()) == flagged_then


def test_the_answers_come_back_in_the_order_sent(served_run):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)
    order = np.random.default_rng(0).permutation(len(components))

    straight = scorer.score(components, amount)
    shuffled = scorer.score(components[order], amount[order])

    np.testing.assert_allclose(shuffled.logits, straight.logits[order], rtol=1e-9, atol=1e-12)
    assert not np.allclose(shuffled.logits, straight.logits)


def test_the_dataset_is_not_needed_to_serve(served_run):
    run_dir, path, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    saved = load_scores(run_dir / "scores-validation.npz")
    path.unlink()

    scored = Scorer.from_run(run_dir).score(components, amount)

    np.testing.assert_allclose(scored.logits, saved.logits, rtol=1e-9, atol=1e-12)


def test_serving_opens_the_three_files_of_the_run_and_never_the_dataset(served_run, monkeypatch):
    """With the dataset still in place: it is not read, and neither is the log beside it."""
    run_dir, path, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    opened = []
    real_open = builtins.open

    def recording(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            opened.append(Path(os.fspath(file)).resolve())
        return real_open(file, *args, **kwargs)

    # `pathlib` opens through `io.open`, everything else through the built-in.
    monkeypatch.setattr(builtins, "open", recording)
    monkeypatch.setattr(io, "open", recording)

    Scorer.from_run(run_dir).score(components[:5], amount[:5])

    monkeypatch.undo()
    assert path.exists() and path.resolve() not in opened
    assert openings_log(path).resolve() not in opened
    # The recording does see what is opened: the run's own three files, and no other.
    in_the_run = {file.name for file in opened if file.parent == run_dir.resolve()}
    assert in_the_run == {"metrics.json", "model.npz", "evaluation.json"}
    assert all(file.parent == run_dir.resolve() for file in opened if file.suffix == ".csv")


def test_the_scorer_knows_which_model_it_holds_and_what_was_chosen_for_it(served_run):
    run_dir, _, _ = served_run
    evaluation = read(run_dir)

    scorer = Scorer.from_run(run_dir)

    assert scorer.model == evaluation["model"]
    assert scorer.model["sha256"] == serving.sha256_of(run_dir / "model.npz")
    assert scorer.choices.to_json() == evaluation["choices"]
    assert scorer.validation == evaluation["validation"]
    assert scorer.features == tuple(read(run_dir, "metrics.json")["features"])
    assert len(scorer.features) == 29 and scorer.time_of_day is False


# ------------------------------------------------------ the time-of-day model


def test_a_model_trained_with_the_time_of_day_is_served_with_it(csv_file, tmp_path):
    path, transactions = csv_file
    run_dir = make_servable(path, tmp_path / "run", "--time-of-day")
    components, amount, seconds = validation_rows(transactions)
    saved = load_scores(run_dir / "scores-validation.npz")
    scorer = Scorer.from_run(run_dir)

    scored = scorer.score(components, amount, seconds)

    assert scorer.time_of_day is True and len(scorer.features) == 31
    np.testing.assert_allclose(scored.logits, saved.logits, rtol=1e-9, atol=1e-12)
    # The time is read: six hours later the same transactions score differently.
    later = scorer.score(components, amount, seconds + 6 * 3600)
    assert np.abs(later.logits - scored.logits).max() > 1e-3


def test_a_model_trained_with_the_time_of_day_refuses_to_score_without_it(csv_file, tmp_path):
    path, transactions = csv_file
    run_dir = make_servable(path, tmp_path / "run", "--time-of-day")
    components, amount, seconds = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)

    with pytest.raises(ValueError, match="needs `seconds`"):
        scorer.score(components, amount)
    with pytest.raises(ValueError, match="3 transactions but 2 times"):
        scorer.score(components[:3], amount[:3], seconds[:2])
    with pytest.raises(ValueError, match="every time must be a finite number"):
        scorer.score(components[:2], amount[:2], [0.0, float("nan")])
    with pytest.raises(ValueError, match="every time must be a finite number"):
        scorer.score(components[:2], amount[:2], [0.0, -1.0])


def test_a_model_trained_without_the_time_does_not_read_it(served_run):
    run_dir, _, transactions = served_run
    components, amount, seconds = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)

    without = scorer.score(components, amount)
    with_time = scorer.score(components, amount, seconds)
    with_nonsense = scorer.score(components, amount, np.full(len(amount), np.nan))

    assert with_time.logits.tolist() == without.logits.tolist()
    assert with_nonsense.logits.tolist() == without.logits.tolist()


# ------------------------------------------------ runs that cannot be served


def test_a_folder_without_a_run_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="there is no finished run in this folder"):
        Scorer.from_run(tmp_path)


def test_a_run_that_is_not_evaluated_is_refused_with_the_commands_that_are_missing(
    csv_file, tmp_path
):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    train(path, run_dir)
    score_engine.main(["--run-dir", str(run_dir)])

    with pytest.raises(SystemExit) as refusal:
        Scorer.from_run(run_dir)

    message = str(refusal.value)
    assert "evaluation.json not found" in message
    assert f"python -m fraudnet.score_engine --run-dir {run_dir}" in message
    assert f"python -m fraudnet.evaluate {run_dir}" in message
    # And the way out when `evaluate` itself would refuse.
    assert "serve the folder that holds its evaluation" in message


def test_a_run_written_before_the_kind_of_run_was_recorded_is_refused_in_words(served_run):
    """Such a folder exists on the author's machine: `runs/engine`, from milestone 2."""
    run_dir, _, _ = served_run
    summary = read(run_dir, "metrics.json")
    del summary["implementation"]
    (run_dir / "metrics.json").write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(SystemExit, match="earlier version of the training script"):
        Scorer.from_run(run_dir)


def test_an_evaluation_of_a_model_that_has_been_replaced_is_refused(served_run):
    """The calibration and the cut in the folder belong to the model that was there before."""
    run_dir, path, _ = served_run
    train(path, run_dir, "--seed", "1")

    with pytest.raises(SystemExit, match="written for another model than the one in the folder"):
        Scorer.from_run(run_dir)


def test_a_run_of_another_kind_is_refused(served_run):
    run_dir, _, _ = served_run
    summary = read(run_dir, "metrics.json")
    summary["implementation"]["name"] = "pytorch"
    (run_dir / "metrics.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "model.pt").write_bytes(b"not read")

    with pytest.raises(SystemExit, match="holds a run of kind 'pytorch'"):
        Scorer.from_run(run_dir)


def test_a_run_trained_on_other_features_than_the_code_builds_is_refused(served_run):
    run_dir, _, _ = served_run
    summary = read(run_dir, "metrics.json")
    summary["features"] = [*summary["features"][:-1], "Amount"]
    (run_dir / "metrics.json").write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(SystemExit, match="but this code now builds"):
        Scorer.from_run(run_dir)


# ------------------------------------------------- input that is not scored


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c, a: (c[:, :27], a), "each transaction needs 28 components"),
        (lambda c, a: (np.column_stack([c, c[:, 0]]), a), "each transaction needs 28 components"),
        (lambda c, a: (c[0], a[:1]), "each transaction needs 28 components"),
        (lambda c, a: (c[:0], a[:0]), "there is no transaction to score"),
        (lambda c, a: (c, a[:-1]), "5 transactions but 4 amounts"),
        (lambda c, a: (np.where(np.eye(5, 28) == 1, np.nan, c), a), "every component must be"),
        (lambda c, a: (np.where(np.eye(5, 28) == 1, np.inf, c), a), "every component must be"),
        (lambda c, a: (c, np.r_[a[:4], np.nan]), "every amount must be"),
        (lambda c, a: (c, np.r_[a[:4], np.inf]), "every amount must be"),
        (lambda c, a: (c, np.r_[a[:4], -0.01]), "every amount must be"),
    ],
)
def test_input_the_model_cannot_score_is_refused(served_run, change, message):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)
    assert scorer.score(components[:5], amount[:5]).rows == 5  # unchanged, the rows are fine

    with pytest.raises(ValueError, match=message):
        scorer.score(*change(components[:5], amount[:5]))


def test_an_amount_of_zero_is_scored(served_run):
    run_dir, _, transactions = served_run
    components, _, _ = validation_rows(transactions)

    scored = Scorer.from_run(run_dir).score(components[:3], [0.0, 0.0, 0.0])

    assert np.isfinite(scored.logits).all() and np.isfinite(scored.probabilities).all()


@pytest.mark.parametrize("broken", [np.inf, -np.inf, np.nan])
def test_a_score_that_is_not_a_number_is_refused_and_not_answered(served_run, broken):
    """Finite values can still be too large for the network's arithmetic."""
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)
    scorer = dataclasses.replace(scorer, predict=lambda x: np.full((len(x), 1), broken))

    with pytest.raises(ValueError, match="too large for the model to score"):
        scorer.score(components[:3], amount[:3])


# ----------------------------------------- contributions (around exercise 9)
#
# `occlusion_contributions` is an exercise. These tests replace it with a
# stand-in that only shows what it was called with, so they hold the code
# around the exercise whether or not it is written. The stand-in is not a
# solution.


@pytest.fixture
def stand_in(monkeypatch):
    """Replaces the exercise and records each call: the scoring function and the row."""
    calls = []

    def recorded(predict, x):
        calls.append((predict, x.copy()))
        return 100.0 * len(calls) + np.arange(len(x), dtype=np.float64)

    monkeypatch.setattr(serving, "occlusion_contributions", recorded)
    return calls


def test_contributions_are_not_worked_out_unless_asked_for(served_run, stand_in):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)

    scored = Scorer.from_run(run_dir).score(components[:3], amount[:3])

    assert scored.contributions is None and stand_in == []


def test_contributions_are_asked_for_one_scaled_row_at_a_time(served_run, stand_in):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)

    scored = scorer.score(components[:3], amount[:3], explain=True)

    # The rows handed over are the model's inputs: built and scaled, worked out
    # here from the raw values and the two arrays saved with the model.
    with np.load(run_dir / "model.npz") as saved:
        scaled = (np.column_stack([components[:3], np.log1p(amount[:3])]) - saved["mean"]) / saved[
            "scale"
        ]
    assert len(stand_in) == 3
    for i, (_, row) in enumerate(stand_in):
        assert row.shape == (29,)
        np.testing.assert_allclose(row, scaled[i], rtol=1e-12)
    # One row of contributions per transaction, in order, as the function returned them.
    assert scored.contributions.shape == (3, 29)
    assert scored.contributions[:, 0].tolist() == [100.0, 200.0, 300.0]
    assert scored.contributions[1].tolist() == (200.0 + np.arange(29)).tolist()


def test_the_scoring_function_handed_over_gives_one_logit_per_row_as_a_flat_array(
    served_run, stand_in
):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    scorer = Scorer.from_run(run_dir)

    scored = scorer.score(components[:4], amount[:4], explain=True)

    predict = stand_in[0][0]
    rows = np.stack([row for _, row in stand_in])
    logits = predict(rows)
    assert logits.shape == (4,)
    np.testing.assert_allclose(logits, scored.logits, rtol=1e-9, atol=1e-12)


def test_contributions_of_the_wrong_shape_are_refused(served_run, monkeypatch):
    run_dir, _, transactions = served_run
    components, amount, _ = validation_rows(transactions)
    monkeypatch.setattr(serving, "occlusion_contributions", lambda predict, x: np.zeros(5))

    with pytest.raises(ValueError, match="one contribution per feature"):
        Scorer.from_run(run_dir).score(components[:2], amount[:2], explain=True)
