"""The training script, end to end, on a small file in the dataset's format."""

import dataclasses
import json

import numpy as np
import pytest

from fraudnet.data.creditcard import load_transactions
from fraudnet.data.pipeline import Part, prepare
from fraudnet.data.preprocess import Standardizer
from fraudnet.engine import MLP
from fraudnet.metrics import confusion_counts
from fraudnet.train_engine import (
    load_model,
    main,
    parse_args,
    resolve_pos_weight,
    save_model,
    train,
)
from fraudnet.training import evaluate, predict_logits


def run(csv_path, run_dir, *extra):
    main(["--data", str(csv_path), "--run-dir", str(run_dir), "--epochs", "3", *extra])
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def test_a_run_writes_its_measurements_and_its_model(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run")

    assert (tmp_path / "run" / "model.npz").exists()
    assert [epoch["epoch"] for epoch in summary["history"]] == [1, 2, 3]
    assert summary["kept_epoch"] == 3  # without patience, the last epoch's weights are kept
    assert (
        summary["validation"]["average_precision"]
        == (summary["history"][-1]["validation_average_precision"])
    )
    assert summary["settings"]["seed"] == 0
    assert len(summary["features"]) == 29


def test_the_summary_describes_the_split_and_leaves_the_test_part_unused(csv_file, tmp_path):
    path, transactions = csv_file

    summary = run(path, tmp_path / "run")

    data = summary["data"]
    assert data["train"]["rows"] + data["validation"]["rows"] + data["test"]["rows"] == 1200
    assert data["train"]["frauds"] == int(transactions.is_fraud[transactions.seconds < 86400].sum())
    assert data["test"] == {"rows": data["test"]["rows"], "used": False}


def test_the_counts_at_probability_one_half_add_up_to_the_validation_rows(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run")

    counts = summary["validation"]["at_probability_0.5"]
    validation = summary["data"]["validation"]
    frauds = counts["true_positives"] + counts["false_negatives"]
    genuine = counts["false_positives"] + counts["true_negatives"]
    assert frauds == validation["frauds"]
    assert frauds + genuine == validation["rows"]


def test_it_learns_the_planted_frauds(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--epochs", "30", "--lr", "0.01")

    chance = summary["data"]["validation"]["fraud_rate"]
    assert summary["validation"]["average_precision"] > 0.8 > 5 * chance


def test_the_same_seed_gives_the_same_run_and_another_seed_does_not(csv_file, tmp_path):
    path, _ = csv_file

    def measures(summary):
        return [(e["train_loss"], e["validation_loss"]) for e in summary["history"]]

    first = run(path, tmp_path / "a", "--seed", "4")
    again = run(path, tmp_path / "b", "--seed", "4")
    other = run(path, tmp_path / "c", "--seed", "5")

    assert measures(first) == measures(again)
    assert measures(first) != measures(other)


def test_no_hidden_sizes_trains_a_single_linear_layer(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--hidden")

    assert summary["settings"]["hidden"] == []
    with np.load(tmp_path / "run" / "model.npz") as saved:
        assert saved["parameter_0"].shape == (29, 1)  # one weight per feature
        assert "parameter_2" not in saved.files


def test_the_time_of_day_flag_gives_the_network_two_more_features(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--time-of-day")

    assert summary["features"][29:] == ["sin(time of day)", "cos(time of day)"]
    with np.load(tmp_path / "run" / "model.npz") as saved:
        assert saved["parameter_0"].shape == (31, 32)  # 31 inputs into the first hidden layer


def test_save_then_load_gives_back_the_same_model(tmp_path):
    rng = np.random.default_rng(0)
    model = MLP(in_features=5, hidden_sizes=[4, 3], rng=rng)
    scaler = Standardizer(mean=rng.normal(size=5), scale=rng.uniform(0.5, 2.0, size=5))
    x = rng.normal(size=(20, 5))

    save_model(tmp_path / "model.npz", model, scaler)
    # The second model starts from different weights; only the file decides the result.
    reloaded = MLP(in_features=5, hidden_sizes=[4, 3], rng=np.random.default_rng(99))
    loaded_scaler = load_model(tmp_path / "model.npz", reloaded)

    np.testing.assert_array_equal(predict_logits(reloaded, x), predict_logits(model, x))
    np.testing.assert_array_equal(loaded_scaler.mean, scaler.mean)
    np.testing.assert_array_equal(loaded_scaler.scale, scaler.scale)


def test_the_saved_model_is_the_one_whose_score_was_reported(csv_file, tmp_path):
    path, _ = csv_file
    args = parse_args(["--data", str(path), "--run-dir", str(tmp_path / "run"), "--epochs", "4"])
    data = prepare(load_transactions(path))

    summary = train(args, data=data)

    reloaded = MLP(in_features=29, hidden_sizes=args.hidden, rng=np.random.default_rng(99))
    scaler = load_model(tmp_path / "run" / "model.npz", reloaded)
    loss, average_precision = evaluate(reloaded, data.validation.x, data.validation.y)
    assert average_precision == summary["validation"]["average_precision"]
    assert loss == summary["validation"]["loss"]
    np.testing.assert_array_equal(scaler.mean, data.standardizer.mean)
    np.testing.assert_array_equal(scaler.scale, data.standardizer.scale)


def test_loading_into_another_architecture_is_refused(csv_file, tmp_path):
    path, _ = csv_file
    run(path, tmp_path / "run")  # hidden sizes 32 and 16
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError, match="this many layers"):
        load_model(tmp_path / "run" / "model.npz", MLP(29, [32], rng))
    with pytest.raises(ValueError, match="but the model expects"):
        load_model(tmp_path / "run" / "model.npz", MLP(29, [32, 8], rng))


def test_a_missing_data_file_says_how_to_get_it(tmp_path):
    with pytest.raises(SystemExit, match="python -m fraudnet.data.creditcard"):
        main(["--data", str(tmp_path / "absent.csv"), "--run-dir", str(tmp_path / "run")])


def test_pos_weight_settings():
    y_train = np.array([[1.0], [0.0], [0.0], [0.0], [0.0]])

    assert resolve_pos_weight("1", y_train) == 1.0
    assert resolve_pos_weight("2.5", y_train) == 2.5
    assert resolve_pos_weight("balanced", y_train) == 4.0  # four genuine rows per fraud
    with pytest.raises(ValueError, match="must be positive"):
        resolve_pos_weight("0", y_train)
    with pytest.raises(ValueError, match="at least one fraud"):
        resolve_pos_weight("balanced", np.zeros((5, 1)))


def test_pos_weight_reaches_the_loss(csv_file, tmp_path):
    path, _ = csv_file

    plain = run(path, tmp_path / "a")
    weighted = run(path, tmp_path / "b", "--pos-weight", "balanced")

    assert weighted["pos_weight"] > 1.0 == plain["pos_weight"]
    # A heavier weight on frauds raises the loss the optimiser sees from the first epoch.
    assert weighted["history"][0]["train_loss"] > plain["history"][0]["train_loss"]


# ------------------------------------------------- what training may not touch


def saved_weights(run_dir):
    with np.load(run_dir / "model.npz") as saved:
        names = sorted(name for name in saved.files if name.startswith("parameter_"))
        return [saved[name] for name in names]


def train_on(data, run_dir, *extra):
    args = parse_args(["--run-dir", str(run_dir), "--epochs", "3", *extra])
    return train(args, data=data), saved_weights(run_dir)


class CountOnly:
    """Stands in for an array that may be counted but never read."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return self.rows

    def _refuse(self, *args, **kwargs):
        raise AssertionError("the test part was read")

    __getitem__ = __iter__ = __array__ = sum = _refuse


def test_training_never_reads_the_test_part(make_transactions, tmp_path):
    data = prepare(make_transactions())
    rows = data.test.rows
    sealed = dataclasses.replace(
        data, test=Part(x=CountOnly(rows), y=CountOnly(rows), amount=CountOnly(rows))
    )

    summary, weights = train_on(data, tmp_path / "plain")
    sealed_summary, sealed_weights = train_on(sealed, tmp_path / "sealed")

    assert sealed_summary["data"]["test"] == {"rows": rows, "used": False}
    assert sealed_summary["history"][-1]["train_loss"] == summary["history"][-1]["train_loss"]
    for ours, theirs in zip(sealed_weights, weights, strict=True):
        np.testing.assert_array_equal(ours, theirs)


def test_the_validation_rows_do_not_influence_the_trained_weights(make_transactions, tmp_path):
    """Validation only measures. Different validation rows must give the same model."""
    data = prepare(make_transactions())
    rng = np.random.default_rng(0)
    other_labels = (rng.uniform(size=data.validation.y.shape) < 0.5).astype(np.float64)
    disturbed = dataclasses.replace(
        data,
        validation=Part(x=data.validation.x + 5.0, y=other_labels, amount=data.validation.amount),
    )

    # 'balanced' is the setting that reads labels, so it is the one that could read the wrong ones.
    summary, weights = train_on(data, tmp_path / "plain", "--pos-weight", "balanced")
    other_summary, other_weights = train_on(
        disturbed, tmp_path / "disturbed", "--pos-weight", "balanced"
    )

    genuine_per_fraud = (data.train.rows - data.train.frauds) / data.train.frauds
    assert summary["pos_weight"] == other_summary["pos_weight"] == genuine_per_fraud
    for ours, theirs in zip(other_weights, weights, strict=True):
        np.testing.assert_array_equal(ours, theirs)
    # The measurements did change, so the disturbance was real.
    assert other_summary["validation"]["loss"] != summary["validation"]["loss"]


# ------------------------------------------------- what the summary reports


def reload(run_dir, hidden=(32, 16)):
    model = MLP(in_features=29, hidden_sizes=hidden, rng=np.random.default_rng(99))
    load_model(run_dir / "model.npz", model)
    return model


def test_the_counts_reported_at_probability_one_half_are_those_of_the_saved_model(
    make_transactions, tmp_path
):
    data = prepare(make_transactions())

    summary, _ = train_on(data, tmp_path / "run")

    logits = predict_logits(reload(tmp_path / "run"), data.validation.x)
    at_logit_zero = confusion_counts(data.validation.y, logits, threshold=0.0)  # probability 0.5
    reported = summary["validation"]["at_probability_0.5"]
    assert reported["true_positives"] == at_logit_zero.true_positives
    assert reported["false_positives"] == at_logit_zero.false_positives
    assert reported["false_negatives"] == at_logit_zero.false_negatives
    assert reported["true_negatives"] == at_logit_zero.true_negatives
    # A cut at logit 0.5 (probability 0.62) gives other counts here, so the check has teeth.
    assert confusion_counts(data.validation.y, logits, threshold=0.5) != at_logit_zero


# Settings under which the validation score peaks at epoch 3 and is lower afterwards.
PEAKS_EARLY = ("--epochs", "10", "--lr", "0.05", "--batch-size", "64", "--weight-decay", "0")


def test_with_patience_the_script_stops_and_reports_and_saves_the_best_epoch(
    make_transactions, tmp_path, monkeypatch
):
    # `should_stop` is exercise 4; a stand-in rule tests the script around it.
    monkeypatch.setattr("fraudnet.training.should_stop", lambda scores, patience: len(scores) == 6)
    data = prepare(make_transactions())

    summary, _ = train_on(data, tmp_path / "run", *PEAKS_EARLY, "--patience", "3")

    scores = [epoch["validation_average_precision"] for epoch in summary["history"]]
    assert len(scores) == 6  # stopped by the rule, not by the 10-epoch limit
    best = scores.index(max(scores)) + 1
    assert best == summary["kept_epoch"] == 3  # not the last epoch, so the check has teeth
    kept = summary["history"][best - 1]
    assert summary["validation"]["average_precision"] == kept["validation_average_precision"]
    assert summary["validation"]["loss"] == kept["validation_loss"]
    # The saved model is the best epoch's model: it scores exactly what the summary reports.
    loss, average_precision = evaluate(
        reload(tmp_path / "run"), data.validation.x, data.validation.y
    )
    assert average_precision == summary["validation"]["average_precision"]
    assert loss == summary["validation"]["loss"]


def test_without_patience_the_same_settings_run_every_epoch_and_keep_the_last(
    make_transactions, tmp_path
):
    data = prepare(make_transactions())

    summary, _ = train_on(data, tmp_path / "run", *PEAKS_EARLY)

    assert len(summary["history"]) == 10
    assert summary["kept_epoch"] == 10
    loss, average_precision = evaluate(
        reload(tmp_path / "run"), data.validation.x, data.validation.y
    )
    assert average_precision == summary["history"][-1]["validation_average_precision"]
    assert loss == summary["history"][-1]["validation_loss"]


def test_of_several_equally_good_epochs_the_script_keeps_the_first(
    make_transactions, tmp_path, monkeypatch
):
    data = prepare(make_transactions())
    # A plain two-epoch run ends with the weights the tied run should keep.
    _, after_two_epochs = train_on(data, tmp_path / "two", "--epochs", "2")
    scores = iter([0.2, 0.6, 0.6, 0.3])
    monkeypatch.setattr("fraudnet.training.evaluate", lambda model, x, y: (0.0, next(scores)))
    monkeypatch.setattr("fraudnet.training.should_stop", lambda scores, patience: False)

    summary, weights = train_on(data, tmp_path / "tied", "--epochs", "4", "--patience", "2")

    assert summary["kept_epoch"] == 2
    for ours, expected in zip(weights, after_two_epochs, strict=True):
        np.testing.assert_array_equal(ours, expected)


# ------------------------------------------- the summary describes the model beside it


def disk_full(*args, **kwargs):
    raise OSError("disk full")


def test_a_run_that_fails_leaves_no_summary_from_an_earlier_run_in_its_folder(
    make_transactions, tmp_path, monkeypatch
):
    """`metrics.json` must describe the model beside it, or not be there."""
    data = prepare(make_transactions())
    train_on(data, tmp_path / "run", "--seed", "1")
    assert (tmp_path / "run" / "metrics.json").exists()

    monkeypatch.setattr("fraudnet.train_engine.save_model", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train_on(data, tmp_path / "run", "--seed", "2")

    # The model in the folder is still seed 1's. Nothing may claim it is seed 2's.
    assert not (tmp_path / "run" / "metrics.json").exists()


def test_a_run_that_fails_while_training_leaves_the_earlier_model_and_its_summary_alone(
    make_transactions, tmp_path, monkeypatch
):
    """Until a new model is saved, the earlier run's model and summary still belong together."""
    data = prepare(make_transactions())
    run_dir = tmp_path / "run"
    train_on(data, run_dir, "--seed", "1")
    summary, model = (run_dir / "metrics.json").read_bytes(), (run_dir / "model.npz").read_bytes()

    def stops_half_way(*args, **kwargs):
        raise RuntimeError("the run stopped half-way")

    monkeypatch.setattr("fraudnet.train_engine.fit", stops_half_way)
    with pytest.raises(RuntimeError, match="stopped half-way"):
        train_on(data, run_dir, "--seed", "2")

    assert (run_dir / "metrics.json").read_bytes() == summary
    assert (run_dir / "model.npz").read_bytes() == model


def test_the_summary_is_written_only_after_the_model(make_transactions, tmp_path, monkeypatch):
    data = prepare(make_transactions())

    monkeypatch.setattr("fraudnet.train_engine.write_summary", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train_on(data, tmp_path / "run")

    assert (tmp_path / "run" / "model.npz").exists()
