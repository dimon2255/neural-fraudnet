"""Scoring a run, and the guard on the test part. Uses the engine's network throughout."""

import json
import shutil
import sys
from datetime import datetime

import numpy as np
import pytest

from fraudnet import evaluate, score_engine, train_engine
from fraudnet.data.creditcard import load_transactions, sha256_of
from fraudnet.data.pipeline import prepare
from fraudnet.engine import MLP
from fraudnet.evaluation import load_scores, log_loss
from fraudnet.metrics import average_precision, confusion_counts
from fraudnet.scoring import openings_log, read_openings, scoring_of_test_part
from fraudnet.training import predict_logits


def train(csv_path, run_dir, *extra):
    train_engine.main(["--data", str(csv_path), "--run-dir", str(run_dir), "--epochs", "3", *extra])
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def score(run_dir, *extra, data=None):
    return load_scores(score_engine.main(["--run-dir", str(run_dir), *extra], data=data))


def saved_model(run_dir, summary):
    model = MLP(len(summary["features"]), summary["settings"]["hidden"], np.random.default_rng(9))
    train_engine.load_model(run_dir / "model.npz", model)
    return model


@pytest.fixture
def run(csv_file, tmp_path):
    """A trained run, with the path of its data file, the prepared data and its summary."""
    path, _ = csv_file
    run_dir = tmp_path / "run"
    summary = train(path, run_dir)
    return run_dir, path, prepare(load_transactions(path)), summary


@pytest.fixture
def evaluated_run(run):
    """The same, with its validation part scored and evaluated: the test part may now be scored."""
    run_dir, path, data, summary = run
    score(run_dir)
    evaluate.main([str(run_dir)])
    return run_dir, path, data, summary


# ------------------------------------------------------- the validation part


def test_scoring_writes_the_saved_models_scores_of_the_validation_rows(run):
    run_dir, _, data, summary = run

    scores = score(run_dir)

    assert scores.part == "validation"
    assert (run_dir / "scores-validation.npz").exists()
    expected = predict_logits(saved_model(run_dir, summary), data.validation.x)
    np.testing.assert_array_equal(scores.logits, expected[:, 0])
    np.testing.assert_array_equal(scores.labels, data.validation.y[:, 0])
    np.testing.assert_array_equal(scores.amounts, data.validation.amount)


def test_the_scores_name_their_model_by_the_hash_of_its_file(run):
    run_dir, *_ = run

    scores = score(run_dir)

    assert scores.model_sha256 == sha256_of(run_dir / "model.npz")
    assert len(scores.model_sha256) == 64


def test_the_scores_give_back_the_figures_the_training_run_reported(run):
    run_dir, _, _, summary = run

    scores = score(run_dir)

    reported = summary["validation"]
    assert average_precision(scores.labels, scores.logits) == reported["average_precision"]
    assert log_loss(scores.labels, scores.logits) == pytest.approx(reported["loss"], rel=1e-12)
    at_half = confusion_counts(scores.labels, scores.logits, threshold=0.0)
    assert at_half.true_positives == reported["at_probability_0.5"]["true_positives"]
    assert at_half.false_positives == reported["at_probability_0.5"]["false_positives"]


def test_scoring_the_validation_part_never_reads_the_test_part(run, seal):
    run_dir, _, data, _ = run

    plain = score(run_dir, data=data)
    sealed = score(run_dir, data=seal(data, "test"))

    np.testing.assert_array_equal(sealed.logits, plain.logits)


def test_scoring_the_validation_part_leaves_no_record_in_the_log(run):
    run_dir, path, *_ = run

    score(run_dir)

    assert read_openings(path) == []
    assert not openings_log(path).exists()


def test_the_run_is_scored_on_the_features_it_was_trained_on(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    summary = train(path, run_dir, "--time-of-day")

    scores = score(run_dir)

    data = prepare(load_transactions(path), time_of_day=True)
    assert data.validation.x.shape[1] == 31
    expected = predict_logits(saved_model(run_dir, summary), data.validation.x)
    np.testing.assert_array_equal(scores.logits, expected[:, 0])


def test_a_run_without_hidden_layers_is_scored_too(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "linear"
    summary = train(path, run_dir, "--hidden")

    scores = score(run_dir)

    assert summary["settings"]["hidden"] == []
    assert (
        average_precision(scores.labels, scores.logits)
        == (summary["validation"]["average_precision"])
    )


def test_the_data_file_can_be_named_when_it_has_moved(run, tmp_path):
    run_dir, path, _, _ = run
    plain = score(run_dir)
    moved = tmp_path / "elsewhere" / "data.csv"
    moved.parent.mkdir()
    shutil.move(path, moved)

    with pytest.raises(SystemExit, match="not found"):
        score(run_dir)
    named = score(run_dir, "--data", str(moved))

    np.testing.assert_array_equal(named.logits, plain.logits)


# --------------------------------------------------------------- refusals


def test_a_folder_without_a_finished_run_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no finished run"):
        score(tmp_path / "nothing-here")


def test_a_run_whose_model_is_gone_is_refused(run):
    run_dir, *_ = run
    (run_dir / "model.npz").unlink()

    with pytest.raises(SystemExit, match="its model is not"):
        score(run_dir)


def test_a_run_of_another_kind_is_sent_to_its_own_script(run):
    run_dir, *_ = run
    summary_path = run_dir / "metrics.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["implementation"]["name"] = "pytorch"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / "model.pt").write_bytes(b"stands in for a PyTorch model")

    with pytest.raises(SystemExit, match="kind 'pytorch'.*fraudnet.score_torch"):
        score(run_dir)


def test_a_model_is_not_scored_on_data_it_was_not_trained_on(
    run, tmp_path, make_transactions, write_csv
):
    run_dir, *_ = run
    other = tmp_path / "other.csv"
    write_csv(other, make_transactions(seed=1))

    with pytest.raises(SystemExit, match="was not trained on the training rows"):
        score(run_dir, "--data", str(other))
    assert not (run_dir / "scores-validation.npz").exists()


# ------------------------------------------------------------- the test part


def test_the_test_part_is_refused_until_the_validation_part_is_evaluated(run, seal):
    run_dir, path, data, _ = run
    score(run_dir)  # scored, but not evaluated: nothing is chosen yet

    with pytest.raises(SystemExit, match="only after the validation part has been evaluated"):
        score(run_dir, "--part", "test", data=seal(data, "test"))  # sealed: refused unread

    assert not (run_dir / "scores-test.npz").exists()
    assert read_openings(path) == []


def test_the_test_part_is_refused_when_the_choices_belong_to_another_model(evaluated_run, seal):
    run_dir, path, data, _ = evaluated_run
    train(path, run_dir, "--seed", "1")  # trained again: evaluation.json describes the old model

    with pytest.raises(SystemExit, match="written for another model"):
        score(run_dir, "--part", "test", data=seal(data, "test"))

    assert not (run_dir / "scores-test.npz").exists()
    assert read_openings(path) == []


def test_once_the_choices_are_made_the_test_part_is_scored(evaluated_run):
    run_dir, _, data, summary = evaluated_run

    scores = score(run_dir, "--part", "test")

    assert scores.part == "test"
    assert scores.model_sha256 == sha256_of(run_dir / "model.npz")
    expected = predict_logits(saved_model(run_dir, summary), data.test.x)
    np.testing.assert_array_equal(scores.logits, expected[:, 0])
    np.testing.assert_array_equal(scores.labels, data.test.y[:, 0])
    np.testing.assert_array_equal(scores.amounts, data.test.amount)


def test_scoring_the_test_part_never_reads_the_validation_part(evaluated_run, seal):
    run_dir, _, data, _ = evaluated_run

    plain = score(run_dir, "--part", "test", data=data)
    sealed = score(run_dir, "--part", "test", data=seal(data, "validation"))

    np.testing.assert_array_equal(sealed.logits, plain.logits)


def test_every_scoring_of_the_test_part_is_recorded_beside_the_data_file(evaluated_run):
    run_dir, path, _, _ = evaluated_run

    score(run_dir, "--part", "test")
    score(run_dir)  # the validation part again: not a use of the test part
    score(run_dir, "--part", "test")

    assert openings_log(path) == path.with_name("creditcard.csv.test-openings.jsonl")
    first, second = read_openings(path)
    for entry in (first, second):
        assert entry["model_sha256"] == sha256_of(run_dir / "model.npz")
        assert entry["data_sha256"] == sha256_of(path)
        assert entry["implementation"] == "engine"
        assert entry["run_dir"] == str(run_dir)
        assert datetime.fromisoformat(entry["time"]).tzinfo is not None
    assert first["time"] <= second["time"]


def test_runs_on_the_same_file_share_one_log(evaluated_run, tmp_path):
    run_dir, path, _, _ = evaluated_run
    other = tmp_path / "other-run"
    train(path, other, "--seed", "1")
    score(other)
    evaluate.main([str(other)])

    score(run_dir, "--part", "test")
    score(other, "--part", "test")

    assert [entry["run_dir"] for entry in read_openings(path)] == [str(run_dir), str(other)]


def test_the_scoring_is_recorded_before_the_test_rows_are_read(evaluated_run, seal):
    """A scoring that fails half-way has still used the test part, and the log says so."""
    run_dir, path, data, _ = evaluated_run

    with pytest.raises(AssertionError, match="the test part was read"):
        score(run_dir, "--part", "test", data=seal(data, "test"))

    assert len(read_openings(path)) == 1
    assert not (run_dir / "scores-test.npz").exists()


def test_the_test_part_is_scored_only_through_the_data_file_the_run_was_trained_on(
    evaluated_run, tmp_path, seal
):
    """A scoring logged beside a copy would be one the evaluation script never sees."""
    run_dir, path, data, _ = evaluated_run
    copy = tmp_path / "copy" / "data.csv"
    copy.parent.mkdir()
    shutil.copy(path, copy)

    with pytest.raises(SystemExit, match="only through the dataset file the run was trained on"):
        # sealed: refused before a test row is read
        score(run_dir, "--part", "test", "--data", str(copy), data=seal(data, "test"))

    assert not (run_dir / "scores-test.npz").exists()
    assert read_openings(copy) == []
    assert read_openings(path) == []


def test_the_recorded_data_file_is_recognised_under_another_spelling_of_its_path(
    evaluated_run, tmp_path
):
    run_dir, path, _, _ = evaluated_run
    (tmp_path / "aside").mkdir()
    spelled = tmp_path / "aside" / ".." / path.name
    assert str(spelled) != str(path)

    score(run_dir, "--part", "test", "--data", str(spelled))

    (entry,) = read_openings(path)
    assert entry["model_sha256"] == sha256_of(run_dir / "model.npz")


def second_name_for(path, folder):
    """Another path that leads to the same file, with another file name; None if there is none.

    A symbolic link where the system allows one, and on Windows the short
    form of the name (CREDIT~1.CSV) where the drive keeps short names.
    """
    link = folder / "link.csv"
    try:
        link.symlink_to(path)
        return link
    except OSError:
        pass
    if sys.platform == "win32":
        import ctypes

        buffer = ctypes.create_unicode_buffer(1024)
        if ctypes.windll.kernel32.GetShortPathNameW(str(path), buffer, len(buffer)):
            short = type(path)(buffer.value)
            if short.name.lower() != path.name.lower():
                return path.with_name(short.name)
    return None


def test_the_scoring_is_logged_beside_the_recorded_path_under_any_name_of_the_file(
    evaluated_run, tmp_path, capsys
):
    """The evaluation script looks for the log beside the path the run recorded, nowhere else."""
    run_dir, path, _, _ = evaluated_run
    other = second_name_for(path, tmp_path)
    if other is None:
        pytest.skip("this system offers no second name for a file")
    assert other.resolve() == path.resolve() and other.name != path.name

    capsys.readouterr()
    score(run_dir, "--part", "test", "--data", str(other))

    (entry,) = read_openings(path)
    assert entry["model_sha256"] == sha256_of(run_dir / "model.npz")
    assert not openings_log(other).exists()
    assert f"entry 1 in {openings_log(path)}," in capsys.readouterr().out


def test_the_validation_part_may_be_scored_from_a_copy_of_the_data_file(evaluated_run, tmp_path):
    run_dir, path, _, _ = evaluated_run
    plain = load_scores(run_dir / "scores-validation.npz")
    copy = tmp_path / "copy.csv"
    shutil.copy(path, copy)

    copied = score(run_dir, "--data", str(copy))

    np.testing.assert_array_equal(copied.logits, plain.logits)
    assert read_openings(copy) == []


def test_each_scoring_of_the_test_part_says_which_entry_of_the_log_it_is(evaluated_run, capsys):
    run_dir, path, _, _ = evaluated_run
    capsys.readouterr()

    score(run_dir, "--part", "test")
    first = capsys.readouterr().out
    score(run_dir, "--part", "test")
    second = capsys.readouterr().out

    assert f"entry 1 in {openings_log(path)}" in first
    assert f"entry 2 in {openings_log(path)}" in second


def test_the_log_can_be_asked_whether_a_model_has_been_scored_on_the_test_part(evaluated_run):
    run_dir, path, _, _ = evaluated_run
    model = sha256_of(run_dir / "model.npz")
    assert scoring_of_test_part(path, model) is None

    score(run_dir, "--part", "test")
    score(run_dir, "--part", "test")

    first, _ = read_openings(path)
    assert scoring_of_test_part(path, model) == first
    assert scoring_of_test_part(path, "0" * 64) is None
