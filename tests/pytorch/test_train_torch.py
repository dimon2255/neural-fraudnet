"""The PyTorch training script, end to end, on a small file in the dataset's format.

These mirror tests/test_train_engine.py and add what only this script does:
precision, resuming, and the two switches whose inner part is an exercise.

Skipped when PyTorch is not installed.
"""

import dataclasses
import itertools
import json

import numpy as np
import pytest

from fraudnet import train_engine
from fraudnet.data.creditcard import load_transactions
from fraudnet.data.pipeline import Part, prepare
from fraudnet.metrics import confusion_counts

torch = pytest.importorskip("torch")

from fraudnet.pytorch import training as pytorch_training
from fraudnet.pytorch.saving import load_model
from fraudnet.pytorch.training import evaluate, predict_logits
from fraudnet.train_torch import main, parse_args, train


def run(csv_path, run_dir, *extra):
    main(["--data", str(csv_path), "--run-dir", str(run_dir), "--epochs", "3", *extra])
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def saved_weights(run_dir):
    return torch.load(run_dir / "model.pt")["weights"]


def train_on(data, run_dir, *extra):
    args = parse_args(["--run-dir", str(run_dir), "--epochs", "3", *extra])
    return train(args, data=data), saved_weights(run_dir)


def same_weights(first, second):
    return first.keys() == second.keys() and all(
        torch.equal(first[name], second[name]) for name in first
    )


def measures(summary):
    return [
        (e["epoch"], e["train_loss"], e["validation_loss"], e["validation_average_precision"])
        for e in summary["history"]
    ]


def tensors(part, dtype=torch.float32):
    return torch.from_numpy(part.x).to(dtype), torch.from_numpy(part.y).to(dtype)


# -------------------------------------------------------------- what a run writes


def test_a_run_writes_its_measurements_its_model_and_a_checkpoint(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run")

    files = sorted(file.name for file in (tmp_path / "run").iterdir())
    assert files == ["checkpoint.pt", "metrics.json", "model.pt"]
    assert [epoch["epoch"] for epoch in summary["history"]] == [1, 2, 3]
    assert summary["kept_epoch"] == 3  # without patience, the last epoch's weights are kept
    assert (
        summary["validation"]["average_precision"]
        == (summary["history"][-1]["validation_average_precision"])
    )
    assert summary["settings"]["seed"] == 0
    assert len(summary["features"]) == 29


def layout(value):
    """The keys of a summary, level by level, without its values."""
    if isinstance(value, dict):
        return {key: layout(inner) for key, inner in value.items()}
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return [layout(value[0])]
    return None


def test_the_summary_has_the_layout_of_the_engine_scripts_summary(csv_file, tmp_path):
    path, _ = csv_file
    train_engine.main(["--data", str(path), "--run-dir", str(tmp_path / "engine"), "--epochs", "3"])
    engine = json.loads((tmp_path / "engine" / "metrics.json").read_text(encoding="utf-8"))

    pytorch = run(path, tmp_path / "pytorch")

    # Only two places differ: the settings this script adds, and which network was trained.
    added = {"device", "float64", "dropout", "schedule", "resume"}
    assert set(pytorch["settings"]) - set(engine["settings"]) == added
    for summary in (engine, pytorch):
        del summary["settings"], summary["implementation"]
    assert layout(pytorch) == layout(engine)
    assert pytorch["data"] == engine["data"]  # both read the same rows the same way
    assert pytorch["features"] == engine["features"]


def test_the_summary_says_which_network_was_trained_and_how(csv_file, tmp_path):
    path, _ = csv_file

    plain = run(path, tmp_path / "plain")["implementation"]
    double = run(path, tmp_path / "double", "--float64")["implementation"]

    assert plain == {
        "name": "pytorch",
        "version": torch.__version__,
        "device": "cpu",
        "precision": "float32",
    }
    assert double["precision"] == "float64"
    assert saved_weights(tmp_path / "plain")["layers.0.weight"].dtype == torch.float32
    assert saved_weights(tmp_path / "double")["layers.0.weight"].dtype == torch.float64


def test_the_summary_describes_the_split_and_leaves_the_test_part_unused(csv_file, tmp_path):
    path, transactions = csv_file

    summary = run(path, tmp_path / "run")

    data = summary["data"]
    assert data["train"]["rows"] + data["validation"]["rows"] + data["test"]["rows"] == 1200
    assert data["train"]["frauds"] == int(transactions.is_fraud[transactions.seconds < 86400].sum())
    assert data["test"] == {"rows": data["test"]["rows"], "used": False}


def test_it_learns_the_planted_frauds(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--epochs", "30", "--lr", "0.01")

    chance = summary["data"]["validation"]["fraud_rate"]
    assert summary["validation"]["average_precision"] > 0.8 > 5 * chance


def test_the_same_seed_gives_the_same_run_and_another_seed_does_not(csv_file, tmp_path):
    path, _ = csv_file

    first = run(path, tmp_path / "a", "--seed", "4")
    again = run(path, tmp_path / "b", "--seed", "4")
    other = run(path, tmp_path / "c", "--seed", "5")

    assert measures(first) == measures(again)
    assert same_weights(saved_weights(tmp_path / "a"), saved_weights(tmp_path / "b"))
    assert measures(first) != measures(other)


def test_no_hidden_sizes_trains_a_single_linear_layer(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--hidden")

    assert summary["settings"]["hidden"] == []
    weights = saved_weights(tmp_path / "run")
    assert sorted(weights) == ["layers.0.bias", "layers.0.weight"]
    assert weights["layers.0.weight"].shape == (1, 29)  # one weight per feature


def test_the_time_of_day_flag_gives_the_network_two_more_features(csv_file, tmp_path):
    path, _ = csv_file

    summary = run(path, tmp_path / "run", "--time-of-day")

    assert summary["features"][29:] == ["sin(time of day)", "cos(time of day)"]
    # 31 inputs into the first hidden layer, in PyTorch's layout of (outputs, inputs).
    assert saved_weights(tmp_path / "run")["layers.0.weight"].shape == (32, 31)


def test_a_missing_data_file_says_how_to_get_it(tmp_path):
    with pytest.raises(SystemExit, match="python -m fraudnet.data.creditcard"):
        main(["--data", str(tmp_path / "absent.csv"), "--run-dir", str(tmp_path / "run")])


def test_pos_weight_reaches_the_loss(csv_file, tmp_path):
    path, _ = csv_file

    plain = run(path, tmp_path / "a")
    weighted = run(path, tmp_path / "b", "--pos-weight", "balanced")

    assert weighted["pos_weight"] > 1.0 == plain["pos_weight"]
    # A heavier weight on frauds raises the loss the optimiser sees from the first epoch.
    assert weighted["history"][0]["train_loss"] > plain["history"][0]["train_loss"]


@pytest.mark.parametrize(
    "setting",
    [("--lr", "0.01"), ("--weight-decay", "0.1"), ("--batch-size", "64"), ("--float64",)],
    ids=["lr", "weight_decay", "batch_size", "float64"],
)
def test_each_training_setting_reaches_the_training(make_transactions, tmp_path, setting):
    data = prepare(make_transactions())

    default, _ = train_on(data, tmp_path / "default")
    changed, _ = train_on(data, tmp_path / "changed", *setting)

    assert measures(changed) != measures(default)


def test_weight_decay_keeps_the_weights_smaller(make_transactions, tmp_path):
    data = prepare(make_transactions())
    settings = ("--epochs", "10", "--lr", "0.01")

    def size(weights):
        return sum(float((w**2).sum()) for name, w in weights.items() if name.endswith("weight"))

    _, free = train_on(data, tmp_path / "free", *settings, "--weight-decay", "0")
    _, held = train_on(data, tmp_path / "held", *settings, "--weight-decay", "0.1")

    assert size(held) < 0.9 * size(free)


def devices_during_training(monkeypatch):
    """Note where the model and its batches are, each time an epoch of training starts."""
    seen = []
    real_epoch = pytorch_training.train_one_epoch

    def recording(model, optimizer, batches, *args, **kwargs):
        seen.append((next(model.parameters()).device.type, batches.x.device.type))
        return real_epoch(model, optimizer, batches, *args, **kwargs)

    monkeypatch.setattr(pytorch_training, "train_one_epoch", recording)
    return seen


def test_by_default_a_run_stays_on_the_processor(csv_file, tmp_path, monkeypatch):
    path, _ = csv_file
    seen = devices_during_training(monkeypatch)

    run(path, tmp_path / "run")

    assert seen == [("cpu", "cpu")] * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics processor here")
def test_a_run_on_the_graphics_processor_trains_there_and_its_model_opens_without_one(
    csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    seen = devices_during_training(monkeypatch)

    summary = run(path, tmp_path / "run", "--device", "cuda")

    # The summary only repeats the flag. This is where the arithmetic really ran.
    assert seen == [("cuda", "cuda")] * 3
    assert summary["implementation"]["device"] == "cuda"
    model, _ = load_model(tmp_path / "run" / "model.pt")
    data = prepare(load_transactions(path))
    _, average_precision = evaluate(model, *tensors(data.validation))
    # Scored again on the processor: the same ranking, up to the last digits of the scores.
    assert average_precision == pytest.approx(summary["validation"]["average_precision"], abs=1e-6)


# ------------------------------------------------- what training may not touch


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
    assert measures(sealed_summary) == measures(summary)
    assert same_weights(sealed_weights, weights)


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
    assert same_weights(other_weights, weights)
    # The measurements did change, so the disturbance was real.
    assert other_summary["validation"]["loss"] != summary["validation"]["loss"]


# ------------------------------------------------- what the summary reports


def score_reloaded(run_dir, part, dtype=torch.float32):
    """Score the validation rows with nothing but the model file."""
    model, scaler = load_model(run_dir / "model.pt")
    x, y = tensors(part, dtype)
    return model, scaler, evaluate(model, x, y)


@pytest.mark.parametrize("precision", [(), ("--float64",)], ids=["float32", "float64"])
def test_the_saved_model_is_the_one_whose_score_was_reported(
    make_transactions, tmp_path, precision
):
    data = prepare(make_transactions())
    dtype = torch.float64 if precision else torch.float32

    summary, _ = train_on(data, tmp_path / "run", "--epochs", "4", *precision)

    model, scaler, (loss, average_precision) = score_reloaded(
        tmp_path / "run", data.validation, dtype
    )
    assert average_precision == summary["validation"]["average_precision"]
    assert loss == summary["validation"]["loss"]
    np.testing.assert_array_equal(scaler.mean, data.standardizer.mean)
    np.testing.assert_array_equal(scaler.scale, data.standardizer.scale)

    logits = predict_logits(model, tensors(data.validation, dtype)[0]).numpy()
    at_logit_zero = confusion_counts(data.validation.y, logits, threshold=0.0)  # probability 0.5
    reported = summary["validation"]["at_probability_0.5"]
    assert reported["true_positives"] == at_logit_zero.true_positives
    assert reported["false_positives"] == at_logit_zero.false_positives
    assert reported["false_negatives"] == at_logit_zero.false_negatives
    assert reported["true_negatives"] == at_logit_zero.true_negatives
    # A cut at logit 0.5 (probability 0.62) gives other counts here, so the check has teeth.
    assert confusion_counts(data.validation.y, logits, threshold=0.5) != at_logit_zero


# Settings under which the validation score peaks early and is lower afterwards.
PEAKS_EARLY = ("--epochs", "12", "--lr", "0.05", "--batch-size", "64", "--weight-decay", "0")


def test_with_patience_the_script_stops_and_reports_and_saves_the_best_epoch(
    make_transactions, tmp_path
):
    data = prepare(make_transactions())

    summary, _ = train_on(data, tmp_path / "run", *PEAKS_EARLY, "--patience", "3")

    scores = [epoch["validation_average_precision"] for epoch in summary["history"]]
    assert len(scores) < 12  # stopped by the rule, not by the 12-epoch limit
    best = scores.index(max(scores)) + 1
    assert best == summary["kept_epoch"] == len(scores) - 3  # three epochs failed to beat it
    kept = summary["history"][best - 1]
    assert summary["validation"]["average_precision"] == kept["validation_average_precision"]
    assert summary["validation"]["loss"] == kept["validation_loss"]
    # The saved model is the best epoch's model: it scores exactly what the summary reports.
    _, _, (loss, average_precision) = score_reloaded(tmp_path / "run", data.validation)
    assert average_precision == summary["validation"]["average_precision"]
    assert loss == summary["validation"]["loss"]


def test_without_patience_the_same_settings_run_every_epoch_and_keep_the_last(
    make_transactions, tmp_path
):
    data = prepare(make_transactions())

    summary, _ = train_on(data, tmp_path / "run", *PEAKS_EARLY)

    assert len(summary["history"]) == 12
    assert summary["kept_epoch"] == 12
    _, _, (loss, average_precision) = score_reloaded(tmp_path / "run", data.validation)
    assert average_precision == summary["history"][-1]["validation_average_precision"]
    assert loss == summary["history"][-1]["validation_loss"]


def test_of_several_equally_good_epochs_the_script_keeps_the_first(
    make_transactions, tmp_path, monkeypatch
):
    data = prepare(make_transactions())
    # A plain two-epoch run ends with the weights the tied run should keep.
    _, after_two_epochs = train_on(data, tmp_path / "two", "--epochs", "2")
    scores = iter([0.2, 0.6, 0.6, 0.3])
    monkeypatch.setattr(pytorch_training, "evaluate", lambda model, x, y: (0.0, next(scores)))
    monkeypatch.setattr(pytorch_training, "should_stop", lambda scores, patience: False)

    summary, weights = train_on(data, tmp_path / "tied", "--epochs", "4", "--patience", "2")

    assert summary["kept_epoch"] == 2
    assert same_weights(weights, after_two_epochs)


# ----------------------------------------------------------------------- resuming


class Interrupted(Exception):
    """Stands in for whatever ends a run before its time."""


def interrupt_during_epoch(monkeypatch, epoch):
    """Make the run fail while it scores the validation rows of the given epoch.

    The epoch's updates have been made by then, but its checkpoint has not
    been written, so the run can only continue from the epoch before.
    """
    real_evaluate = pytorch_training.evaluate
    calls = itertools.count(1)

    def evaluate_or_fail(model, x, y):
        if next(calls) == epoch:
            raise Interrupted
        return real_evaluate(model, x, y)

    monkeypatch.setattr(pytorch_training, "evaluate", evaluate_or_fail)


def interrupted_then_resumed(data, run_dir, settings, epoch):
    """Run until `epoch` fails, then run again with --resume."""
    with pytest.MonkeyPatch.context() as patch:
        interrupt_during_epoch(patch, epoch)
        with pytest.raises(Interrupted):
            train_on(data, run_dir, *settings)
    assert not (run_dir / "metrics.json").exists()  # the first attempt did not finish
    return train_on(data, run_dir, *settings, "--resume")


def test_an_interrupted_run_resumes_to_the_result_of_an_uninterrupted_one(
    make_transactions, tmp_path
):
    data = prepare(make_transactions())
    settings = ("--epochs", "6")
    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)

    resumed, resumed_weights = interrupted_then_resumed(
        data, tmp_path / "resumed", settings, epoch=4
    )

    assert len(resumed["history"]) == 6
    assert measures(resumed) == measures(straight)
    assert resumed["validation"] == straight["validation"]
    assert same_weights(resumed_weights, straight_weights)


def test_with_early_stopping_the_best_weights_survive_an_interruption(make_transactions, tmp_path):
    data = prepare(make_transactions())
    settings = (*PEAKS_EARLY, "--patience", "3")
    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)
    last = len(straight["history"])
    # The run is interrupted in its last epoch, after its best one. The weights
    # it ends with are then never computed again: they can only come out of the checkpoint.
    assert straight["kept_epoch"] < last < 12

    resumed, resumed_weights = interrupted_then_resumed(
        data, tmp_path / "resumed", settings, epoch=last
    )

    assert measures(resumed) == measures(straight)
    assert resumed["kept_epoch"] == straight["kept_epoch"]
    assert resumed["validation"] == straight["validation"]
    assert same_weights(resumed_weights, straight_weights)


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (("--hidden", "8"), "hidden"),
        (("--epochs", "5"), "epochs"),
        (("--batch-size", "64"), "batch_size"),
        (("--lr", "0.5"), "lr"),
        (("--weight-decay", "0"), "weight_decay"),
        (("--pos-weight", "balanced"), "pos_weight"),
        (("--seed", "1"), "seed"),
        (("--time-of-day",), "time_of_day"),
        (("--patience", "2"), "patience"),
        (("--float64",), "float64"),
        (("--dropout", "0.3"), "dropout"),
        (("--schedule", "warmup-cosine"), "schedule"),
        pytest.param(
            ("--device", "cuda"),
            "device",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics processor"),
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_resuming_under_any_other_setting_is_refused(
    make_transactions, tmp_path, monkeypatch, change, named
):
    # The schedule's formula is exercise 6; a stand-in lets this check run without it.
    monkeypatch.setattr("fraudnet.pytorch.schedule.warmup_cosine", lambda step, warmup, total: 1.0)
    data = prepare(make_transactions())
    train_on(data, tmp_path / "run")

    # The message names the one setting that was changed, and no other.
    with pytest.raises(ValueError, match=f"these differ: {named}$"):
        train_on(data, tmp_path / "run", *change, "--resume")


def test_a_run_that_was_moved_resumes_from_its_new_place(make_transactions, tmp_path):
    """Where the run folder and the data file are does not decide what a run computes."""
    data = prepare(make_transactions())
    settings = ("--epochs", "6")
    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)
    with pytest.MonkeyPatch.context() as patch:
        interrupt_during_epoch(patch, 4)
        with pytest.raises(Interrupted):
            train_on(data, tmp_path / "first", *settings, "--data", "one.csv")

    (tmp_path / "first").rename(tmp_path / "moved")
    resumed, resumed_weights = train_on(
        data, tmp_path / "moved", *settings, "--data", "other/place.csv", "--resume"
    )

    assert measures(resumed) == measures(straight)
    assert same_weights(resumed_weights, straight_weights)


@pytest.mark.parametrize("array", ["x", "y"], ids=["a_feature", "a_label"])
@pytest.mark.parametrize("part", ["train", "validation"])
def test_resuming_on_other_rows_is_refused(make_transactions, tmp_path, part, array):
    """The settings name the file, not its content. The rows themselves have to match too."""
    data = prepare(make_transactions())
    train_on(data, tmp_path / "run")
    old = getattr(data, part)
    changed = getattr(old, array).copy()
    # One value, in a middle row and a middle column: a fingerprint that looked
    # only at the edges of an array would not see it.
    place = (changed.shape[0] // 2, changed.shape[1] // 2)
    changed[place] = 1.0 - changed[place]
    assert changed[place] != getattr(old, array)[place]
    other = dataclasses.replace(data, **{part: dataclasses.replace(old, **{array: changed})})

    with pytest.raises(ValueError, match="these differ: prepared_data$"):
        train_on(other, tmp_path / "run", "--resume")


def test_a_run_that_fails_leaves_no_summary_from_an_earlier_run_in_its_folder(
    make_transactions, tmp_path, monkeypatch
):
    """`metrics.json` must describe the model beside it, or not be there."""
    data = prepare(make_transactions())
    train_on(data, tmp_path / "run", "--seed", "1")
    assert (tmp_path / "run" / "metrics.json").exists()

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("fraudnet.train_torch.save_model", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train_on(data, tmp_path / "run", "--seed", "2")

    # The model in the folder is still seed 1's. Nothing may claim it is seed 2's.
    assert not (tmp_path / "run" / "metrics.json").exists()


def test_a_run_that_fails_while_training_leaves_the_earlier_model_and_its_summary_alone(
    make_transactions, tmp_path
):
    """Until a new model is saved, the earlier run's model and summary still belong together."""
    data = prepare(make_transactions())
    run_dir = tmp_path / "run"
    train_on(data, run_dir, "--seed", "1")
    summary, model = (run_dir / "metrics.json").read_bytes(), (run_dir / "model.pt").read_bytes()

    with pytest.MonkeyPatch.context() as patch:
        interrupt_during_epoch(patch, 2)
        with pytest.raises(Interrupted):
            train_on(data, run_dir, "--seed", "2")

    assert (run_dir / "metrics.json").read_bytes() == summary
    assert (run_dir / "model.pt").read_bytes() == model


def test_the_summary_is_written_only_after_the_model(make_transactions, tmp_path, monkeypatch):
    data = prepare(make_transactions())

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("fraudnet.train_torch.write_summary", disk_full)
    with pytest.raises(OSError, match="disk full"):
        train_on(data, tmp_path / "run")

    assert (tmp_path / "run" / "model.pt").exists()


def test_resuming_where_there_is_no_run_says_so(make_transactions, tmp_path):
    data = prepare(make_transactions())

    with pytest.raises(SystemExit, match="there is no run here to resume"):
        train_on(data, tmp_path / "empty", "--resume")


def test_resuming_a_finished_run_changes_nothing(make_transactions, tmp_path):
    data = prepare(make_transactions())
    finished, weights = train_on(data, tmp_path / "run")

    again, weights_again = train_on(data, tmp_path / "run", "--resume")

    assert measures(again) == measures(finished)
    assert again["validation"] == finished["validation"]
    assert same_weights(weights_again, weights)


# ------------------------------------------------- around the two exercises
# The forward pass of `Dropout` is exercise 5 and `warmup_cosine` is exercise 6.
# A stand-in for each checks the script around it, written or not.


def use_pytorchs_dropout(monkeypatch):
    monkeypatch.setattr("fraudnet.pytorch.model.Dropout", torch.nn.Dropout)


def test_with_dropout_the_reported_score_is_the_saved_models_score_in_evaluation_mode(
    make_transactions, tmp_path, monkeypatch
):
    use_pytorchs_dropout(monkeypatch)
    data = prepare(make_transactions())

    summary, _ = train_on(data, tmp_path / "run", "--dropout", "0.5", "--epochs", "4")

    model, _, (loss, average_precision) = score_reloaded(tmp_path / "run", data.validation)
    assert model.dropout == 0.5
    assert sum(isinstance(layer, torch.nn.Dropout) for layer in model.layers) == 2
    # Scored in training mode, half the hidden values would be dropped at
    # random and these numbers would not repeat.
    assert average_precision == summary["validation"]["average_precision"]
    assert loss == summary["validation"]["loss"]


def test_with_dropout_a_seed_still_reproduces_the_run_and_an_interrupted_run_still_resumes(
    make_transactions, tmp_path, monkeypatch
):
    use_pytorchs_dropout(monkeypatch)
    data = prepare(make_transactions())
    settings = ("--dropout", "0.5", "--epochs", "5")

    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)
    plain, _ = train_on(data, tmp_path / "plain", "--epochs", "5")
    with pytest.MonkeyPatch.context() as patch:
        interrupt_during_epoch(patch, epoch=3)
        with pytest.raises(Interrupted):
            train_on(data, tmp_path / "resumed", *settings)
    resumed, resumed_weights = train_on(data, tmp_path / "resumed", *settings, "--resume")

    assert measures(straight) != measures(plain)  # dropout did change the training
    assert measures(resumed) == measures(straight)
    assert same_weights(resumed_weights, straight_weights)


def test_a_schedule_is_asked_for_every_update_of_the_run_and_changes_the_training(
    make_transactions, tmp_path, monkeypatch
):
    asked = []

    def falling(step, warmup_steps, total_steps):
        asked.append((step, warmup_steps, total_steps))
        return 1.0 - step / total_steps

    monkeypatch.setattr("fraudnet.pytorch.schedule.warmup_cosine", falling)
    data = prepare(make_transactions())
    settings = ("--epochs", "5", "--batch-size", "64")
    updates = 5 * -(-data.train.rows // 64)  # five epochs of ceil(rows / 64) batches

    constant, _ = train_on(data, tmp_path / "constant", *settings)
    scheduled, _ = train_on(data, tmp_path / "scheduled", *settings, "--schedule", "warmup-cosine")

    # Once when the schedule is built, then once after every update.
    assert [step for step, _, _ in asked] == list(range(updates + 1))
    assert {(warmup, total) for _, warmup, total in asked} == {(round(0.05 * updates), updates)}
    assert measures(scheduled) != measures(constant)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics processor here")
def test_on_the_graphics_processor_an_interrupted_run_with_dropout_resumes_to_the_same_result(
    make_transactions, tmp_path, monkeypatch
):
    # There the dropout masks come from the graphics processor's own generator,
    # which the checkpoint has to carry as well.
    use_pytorchs_dropout(monkeypatch)
    data = prepare(make_transactions())
    settings = ("--device", "cuda", "--dropout", "0.5", "--epochs", "5")

    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)
    resumed, resumed_weights = interrupted_then_resumed(
        data, tmp_path / "resumed", settings, epoch=3
    )

    assert measures(resumed) == measures(straight)
    assert same_weights(resumed_weights, straight_weights)


def test_asking_for_a_graphics_processor_that_is_not_there_says_so(
    make_transactions, tmp_path, monkeypatch
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(SystemExit, match="finds no graphics processor"):
        train_on(prepare(make_transactions()), tmp_path / "run", "--device", "cuda")


def test_a_schedule_that_answers_with_a_numpy_number_can_still_be_resumed(
    make_transactions, tmp_path, monkeypatch
):
    # A formula written with NumPy returns NumPy's own kind of number. If that
    # reached the checkpoint, the restricted loader would refuse the file.
    monkeypatch.setattr(
        "fraudnet.pytorch.schedule.warmup_cosine",
        lambda step, warmup, total: np.float64(1.0 - step / total),
    )
    data = prepare(make_transactions())
    settings = ("--epochs", "5", "--batch-size", "64", "--schedule", "warmup-cosine")

    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)
    resumed, resumed_weights = interrupted_then_resumed(
        data, tmp_path / "resumed", settings, epoch=3
    )

    assert measures(resumed) == measures(straight)
    assert same_weights(resumed_weights, straight_weights)


def test_with_a_schedule_an_interrupted_run_resumes_to_the_same_result(
    make_transactions, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "fraudnet.pytorch.schedule.warmup_cosine", lambda step, warmup, total: 1.0 - step / total
    )
    data = prepare(make_transactions())
    settings = ("--epochs", "5", "--batch-size", "64", "--schedule", "warmup-cosine")

    straight, straight_weights = train_on(data, tmp_path / "straight", *settings)
    with pytest.MonkeyPatch.context() as patch:
        interrupt_during_epoch(patch, epoch=3)
        with pytest.raises(Interrupted):
            train_on(data, tmp_path / "resumed", *settings)
    resumed, resumed_weights = train_on(data, tmp_path / "resumed", *settings, "--resume")

    assert measures(resumed) == measures(straight)
    assert same_weights(resumed_weights, straight_weights)
