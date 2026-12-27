"""The tree baseline: its training script, its saved model and its scoring script.

Skipped when scikit-learn is not installed.
"""

import dataclasses
import json
import warnings

import numpy as np
import pytest

pytest.importorskip("sklearn")

import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from fraudnet import evaluate, score_engine, score_trees, train_trees
from fraudnet.data.creditcard import load_transactions, sha256_of
from fraudnet.data.pipeline import prepare
from fraudnet.data.preprocess import build_features
from fraudnet.evaluation import load_scores, log_loss
from fraudnet.metrics import average_precision, confusion_counts
from fraudnet.scoring import read_openings
from fraudnet.train_trees import build_model, load_model, parse_args, save_model, train


def run(csv_path, run_dir, *extra):
    train_trees.main(["--data", str(csv_path), "--run-dir", str(run_dir), "--trees", "20", *extra])
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def train_on(data, run_dir, *extra):
    args = parse_args(["--run-dir", str(run_dir), "--trees", "20", *extra])
    return train(args, data=data)


def reload(run_dir):
    summary = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return load_model(run_dir / "model.pkl", summary["model_sha256"])


def score(run_dir, *extra, data=None):
    return load_scores(score_trees.main(["--run-dir", str(run_dir), *extra], data=data))


# ----------------------------------------------------------------- training


def test_a_run_writes_its_model_and_its_summary(csv_file, tmp_path):
    path, transactions = csv_file

    summary = run(path, tmp_path / "run")

    assert sorted(file.name for file in (tmp_path / "run").iterdir()) == [
        "metrics.json",
        "model.pkl",
    ]
    assert summary["implementation"] == {
        "name": "trees",
        "library": "scikit-learn",
        "version": sklearn.__version__,
    }
    assert len(summary["features"]) == 29
    assert summary["settings"]["trees"] == 20
    data = summary["data"]
    assert data["train"]["rows"] + data["validation"]["rows"] + data["test"]["rows"] == 1200
    assert data["train"]["frauds"] == int(transactions.is_fraud[transactions.seconds < 86400].sum())
    assert data["test"] == {"rows": data["test"]["rows"], "used": False}
    assert summary["model_sha256"] == sha256_of(tmp_path / "run" / "model.pkl")


def test_the_reported_figures_are_those_of_the_saved_model(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run")

    validation = prepare(load_transactions(path)).validation
    model, _ = reload(tmp_path / "run")
    logits, labels = model.decision_function(validation.x), validation.y[:, 0]
    reported = summary["validation"]
    assert reported["average_precision"] == average_precision(labels, logits)
    assert reported["loss"] == log_loss(labels, logits)
    counts = confusion_counts(labels, logits, threshold=0.0)
    assert reported["at_probability_0.5"]["true_positives"] == counts.true_positives
    assert reported["at_probability_0.5"]["false_positives"] == counts.false_positives
    assert reported["at_probability_0.5"]["recall"] == counts.recall


def test_it_learns_the_planted_frauds(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run")

    fraud_rate = summary["data"]["validation"]["fraud_rate"]
    assert summary["validation"]["average_precision"] > 10 * fraud_rate


def test_the_defaults_are_the_settings_the_search_chose():
    args = parse_args([])

    assert (args.trees, args.learning_rate, args.leaves, args.l2, args.min_leaf_rows) == (
        100,
        0.1,
        31,
        1.0,
        20,
    )
    assert str(args.run_dir.as_posix()) == "runs/trees"


def test_the_settings_reach_the_model(csv_file, tmp_path):
    path, _ = csv_file
    flags = ["--trees", "7", "--learning-rate", "0.3", "--leaves", "5", "--l2", "2.5"]

    train_trees.main(
        ["--data", str(path), "--run-dir", str(tmp_path / "run"), *flags, "--min-leaf-rows", "9"]
    )

    model, _ = reload(tmp_path / "run")
    assert model.n_iter_ == 7
    settings = model.get_params()
    assert settings["max_iter"] == 7
    assert settings["learning_rate"] == 0.3
    assert settings["max_leaf_nodes"] == 5
    assert settings["l2_regularization"] == 2.5
    assert settings["min_samples_leaf"] == 9


def test_early_stopping_is_off_so_every_tree_asked_for_is_built():
    model = build_model(parse_args(["--trees", "33"]))

    assert model.get_params()["early_stopping"] is False
    assert model.get_params()["max_iter"] == 33


def test_nothing_in_the_training_is_random(make_transactions, tmp_path):
    data = prepare(make_transactions())

    first = train_on(data, tmp_path / "first")
    second = train_on(data, tmp_path / "second")

    assert first["validation"] == second["validation"]
    ours, theirs = reload(tmp_path / "first")[0], reload(tmp_path / "second")[0]
    np.testing.assert_array_equal(
        ours.decision_function(data.validation.x), theirs.decision_function(data.validation.x)
    )


def test_more_trees_is_another_model(make_transactions, tmp_path):
    """So the test above could tell two models apart."""
    data = prepare(make_transactions())

    train_on(data, tmp_path / "few")
    train_on(data, tmp_path / "many", "--trees", "40")

    few, many = reload(tmp_path / "few")[0], reload(tmp_path / "many")[0]
    assert not np.array_equal(
        few.decision_function(data.validation.x), many.decision_function(data.validation.x)
    )


def test_scaling_the_features_makes_no_difference_to_a_tree(make_transactions):
    transactions = make_transactions()
    data = prepare(transactions)
    unscaled = build_features(transactions)
    in_train = transactions.seconds < 24 * 3600
    in_validation = (transactions.seconds >= 24 * 3600) & (transactions.seconds < 36 * 3600)
    labels = data.train.y[:, 0]

    on_scaled = build_model(parse_args(["--trees", "20"])).fit(data.train.x, labels)
    on_unscaled = build_model(parse_args(["--trees", "20"])).fit(unscaled[in_train], labels)

    np.testing.assert_allclose(
        on_unscaled.decision_function(unscaled[in_validation]),
        on_scaled.decision_function(data.validation.x),
        rtol=1e-9,
    )


def test_the_time_of_day_flag_gives_the_model_two_more_features(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--time-of-day")

    assert len(summary["features"]) == 31
    assert reload(tmp_path / "run")[0].n_features_in_ == 31


def test_training_never_reads_the_test_part(make_transactions, tmp_path, seal):
    data = prepare(make_transactions())

    summary = train_on(data, tmp_path / "plain")
    sealed_summary = train_on(seal(data, "test"), tmp_path / "sealed")

    assert sealed_summary["data"]["test"] == {"rows": data.test.rows, "used": False}
    assert sealed_summary["validation"] == summary["validation"]


def test_the_validation_rows_do_not_influence_the_model(make_transactions, tmp_path):
    """Validation only measures. Different validation rows must give the same model."""
    data = prepare(make_transactions())
    other_labels = 1.0 - data.validation.y
    disturbed = dataclasses.replace(
        data,
        validation=dataclasses.replace(data.validation, x=data.validation.x + 5.0, y=other_labels),
    )

    train_on(data, tmp_path / "plain")
    train_on(disturbed, tmp_path / "disturbed")

    plain, other = reload(tmp_path / "plain")[0], reload(tmp_path / "disturbed")[0]
    np.testing.assert_array_equal(
        plain.decision_function(data.train.x), other.decision_function(data.train.x)
    )


def test_a_missing_data_file_says_how_to_get_it(tmp_path):
    with pytest.raises(SystemExit, match="python -m fraudnet.data.creditcard"):
        train_trees.main(["--data", str(tmp_path / "absent.csv"), "--run-dir", str(tmp_path)])


# ------------------------------------------- the files of a run, in order


def disk_full(*args, **kwargs):
    raise OSError("disk full")


def test_a_run_that_fails_leaves_no_summary_from_an_earlier_run_in_its_folder(
    make_transactions, tmp_path, monkeypatch
):
    """`metrics.json` must describe the model beside it, or not be there."""
    data = prepare(make_transactions())
    train_on(data, tmp_path / "run")
    assert (tmp_path / "run" / "metrics.json").exists()

    monkeypatch.setattr("fraudnet.train_trees.save_model", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train_on(data, tmp_path / "run", "--trees", "30")

    assert not (tmp_path / "run" / "metrics.json").exists()


def test_a_run_that_fails_while_training_leaves_the_earlier_model_and_its_summary_alone(
    make_transactions, tmp_path, monkeypatch
):
    data = prepare(make_transactions())
    run_dir = tmp_path / "run"
    train_on(data, run_dir)
    summary, model = (run_dir / "metrics.json").read_bytes(), (run_dir / "model.pkl").read_bytes()

    def stops_half_way(*args, **kwargs):
        raise RuntimeError("the run stopped half-way")

    monkeypatch.setattr("fraudnet.train_trees.build_model", stops_half_way)
    with pytest.raises(RuntimeError, match="stopped half-way"):
        train_on(data, run_dir, "--trees", "30")

    assert (run_dir / "metrics.json").read_bytes() == summary
    assert (run_dir / "model.pkl").read_bytes() == model


def test_the_summary_is_written_only_after_the_model(make_transactions, tmp_path, monkeypatch):
    data = prepare(make_transactions())

    monkeypatch.setattr("fraudnet.train_trees.write_summary", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train_on(data, tmp_path / "run")

    assert (tmp_path / "run" / "model.pkl").exists()
    assert not (tmp_path / "run" / "model.pkl.partial").exists()


# ---------------------------------------------------------- the saved model


def test_save_then_load_gives_back_the_same_model_and_scaler(make_transactions, tmp_path):
    data = prepare(make_transactions())
    model = build_model(parse_args(["--trees", "10"])).fit(data.train.x, data.train.y[:, 0])
    path = tmp_path / "model.pkl"

    save_model(path, model, data.standardizer)
    loaded, standardizer = load_model(path, sha256_of(path))

    np.testing.assert_array_equal(
        loaded.decision_function(data.validation.x), model.decision_function(data.validation.x)
    )
    np.testing.assert_array_equal(standardizer.mean, data.standardizer.mean)
    np.testing.assert_array_equal(standardizer.scale, data.standardizer.scale)


def must_not_be_called(*args, **kwargs):
    raise AssertionError("the file was opened")


def test_a_model_file_that_is_not_the_one_the_run_wrote_is_refused_unopened(
    csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    summary = run(path, tmp_path / "run")
    model_path = tmp_path / "run" / "model.pkl"
    model_path.write_bytes(model_path.read_bytes() + b"\x00")
    monkeypatch.setattr("fraudnet.train_trees.pickle.load", must_not_be_called)

    with pytest.raises(ValueError, match="is not the file the training run wrote.*not opened"):
        load_model(model_path, summary["model_sha256"])


def test_a_model_saved_by_another_version_of_scikit_learn_is_refused(
    csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    summary = run(path, tmp_path / "run")

    def from_another_version(file):
        warnings.warn(
            InconsistentVersionWarning(
                estimator_name="HistGradientBoostingClassifier",
                current_sklearn_version=sklearn.__version__,
                original_sklearn_version="0.24.2",
            ),
            stacklevel=1,
        )
        raise AssertionError("the warning was not turned into a refusal")

    monkeypatch.setattr("fraudnet.train_trees.pickle.load", from_another_version)

    with pytest.raises(ValueError, match="saved by scikit-learn 0.24.2"):
        load_model(tmp_path / "run" / "model.pkl", summary["model_sha256"])


# ------------------------------------------------------------------ scoring


def test_scoring_writes_the_saved_models_scores_of_the_validation_rows(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    summary = run(path, run_dir)
    data = prepare(load_transactions(path))

    scores = score(run_dir)

    model, _ = reload(run_dir)
    np.testing.assert_array_equal(scores.logits, model.decision_function(data.validation.x))
    np.testing.assert_array_equal(scores.labels, data.validation.y[:, 0])
    np.testing.assert_array_equal(scores.amounts, data.validation.amount)
    assert scores.model_sha256 == sha256_of(run_dir / "model.pkl") == summary["model_sha256"]
    assert (
        average_precision(scores.labels, scores.logits)
        == (summary["validation"]["average_precision"])
    )


def test_scoring_refuses_a_model_file_that_was_changed(csv_file, tmp_path, monkeypatch):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    run(path, run_dir)
    (run_dir / "model.pkl").write_bytes((run_dir / "model.pkl").read_bytes()[:-1] + b"\x00")
    monkeypatch.setattr("fraudnet.train_trees.pickle.load", must_not_be_called)

    with pytest.raises(SystemExit, match="is not the file the training run wrote"):
        score(run_dir)
    assert not (run_dir / "scores-validation.npz").exists()


def test_scoring_the_validation_part_never_reads_the_test_part(csv_file, tmp_path, seal):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    run(path, run_dir)
    data = prepare(load_transactions(path))

    plain = score(run_dir, data=data)
    sealed = score(run_dir, data=seal(data, "test"))

    np.testing.assert_array_equal(sealed.logits, plain.logits)


def test_each_scoring_script_refuses_a_run_of_the_other_kind(csv_file, tmp_path):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    run(path, run_dir)

    with pytest.raises(SystemExit, match="kind 'trees'.*fraudnet.score_trees"):
        score_engine.main(["--run-dir", str(run_dir)])


def test_a_tree_run_goes_through_the_whole_evaluation(csv_file, tmp_path, seal):
    path, _ = csv_file
    run_dir = tmp_path / "run"
    run(path, run_dir)
    data = prepare(load_transactions(path))

    with pytest.raises(SystemExit, match="only after the validation part has been evaluated"):
        score(run_dir, "--part", "test", data=seal(data, "test"))

    validation = score(run_dir)
    (evaluation,) = evaluate.main([str(run_dir)])
    test = score(run_dir, "--part", "test")
    (final,) = evaluate.main([str(run_dir), "--test"])

    assert evaluation["model"]["file"] == "model.pkl"
    assert evaluation["model"]["implementation"]["name"] == "trees"
    assert evaluation["validation"]["average_precision"] == average_precision(
        validation.labels, validation.logits
    )
    model, _ = reload(run_dir)
    np.testing.assert_array_equal(test.logits, model.decision_function(data.test.x))
    assert final["test"]["average_precision"] == average_precision(test.labels, test.logits)
    assert final["choices"] == evaluation["choices"]
    assert [entry["implementation"] for entry in read_openings(path)] == ["trees"]
