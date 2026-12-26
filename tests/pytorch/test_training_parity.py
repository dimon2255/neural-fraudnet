"""The engine and PyTorch, trained side by side: whole runs must agree.

tests/engine/test_torch_parity.py compares single operations and optimiser
steps. These tests compare training runs made by the two real training loops.

Skipped when PyTorch is not installed. The last test also needs the dataset
file and is skipped without it.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from fraudnet.data.batches import iterate_minibatches
from fraudnet.data.creditcard import DEFAULT_PATH, load_transactions
from fraudnet.data.pipeline import prepare
from fraudnet.engine import MLP
from fraudnet.training import EpochResult

torch = pytest.importorskip("torch")

from fraudnet.pytorch import parity
from fraudnet.pytorch.model import TorchMLP, copy_engine_weights
from fraudnet.pytorch.parity import EngineOrderBatches, Parity, compare, largest_weight_difference

REAL_FILE = Path(__file__).resolve().parents[2] / DEFAULT_PATH

SETTINGS = {
    "hidden_sizes": [16, 8],
    "epochs": 4,
    "batch_size": 64,
    "lr": 0.01,
    "weight_decay": 1e-3,
}


def assert_same_run(result):
    """Every epoch's measurements and the final weights agree to within rounding."""
    for ours, theirs in zip(result.engine, result.pytorch, strict=True):
        assert theirs.epoch == ours.epoch
        assert theirs.train_loss == pytest.approx(ours.train_loss, rel=1e-9)
        assert theirs.validation_loss == pytest.approx(ours.validation_loss, rel=1e-9)
        assert theirs.validation_average_precision == pytest.approx(
            ours.validation_average_precision, abs=1e-12
        )
    assert result.largest_weight_difference < 1e-9
    # Training did move the weights, by far more than the tolerance above.
    assert result.largest_weight_change > 0.01


def arrays(data):
    return data.train.x, data.train.y, data.validation.x, data.validation.y


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({}, id="default"),
        pytest.param({"pos_weight": 7.0}, id="class_weight"),
        pytest.param({"weight_decay": 0.0}, id="no_weight_decay"),
        pytest.param({"hidden_sizes": []}, id="no_hidden_layer"),
        pytest.param({"hidden_sizes": [12, 12, 12]}, id="three_hidden_layers"),
    ],
)
def test_pytorch_follows_the_engine_through_a_whole_training_run(make_transactions, changes):
    data = prepare(make_transactions(rows=3000))

    result = compare(*arrays(data), **{**SETTINGS, **changes})

    assert len(result.engine) == 4
    assert_same_run(result)


def test_they_stop_early_at_the_same_epoch_and_keep_the_same_weights(make_transactions):
    data = prepare(make_transactions())
    # Settings under which the validation score peaks early and then falls.
    settings = {**SETTINGS, "epochs": 12, "lr": 0.05, "weight_decay": 0.0, "patience": 2}

    result = compare(*arrays(data), **settings)

    assert len(result.engine) < 12  # the rule did stop the run
    scores = [epoch.validation_average_precision for epoch in result.engine]
    assert scores.index(max(scores)) + 1 < len(scores)  # and the kept epoch is not the last
    assert_same_run(result)


def test_the_measures_tell_two_different_runs_apart(make_transactions):
    """The agreement above is not automatic: another seed gives visibly different numbers."""
    data = prepare(make_transactions(rows=3000))

    first = compare(*arrays(data), **SETTINGS, seed=0)
    second = compare(*arrays(data), **SETTINGS, seed=1)

    relative = abs(first.engine[-1].train_loss - second.engine[-1].train_loss)
    assert relative / first.engine[-1].train_loss > 1e-4  # against a tolerance of 1e-9


def measures(history):
    return [
        (epoch.train_loss, epoch.validation_loss, epoch.validation_average_precision)
        for epoch in history
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"hidden_sizes": [8]},
        {"epochs": 3},
        {"batch_size": 32},
        {"lr": 0.02},
        {"weight_decay": 0.1},
        {"pos_weight": 7.0},
        {"seed": 1},
    ],
    ids=lambda change: next(iter(change)),
)
def test_every_setting_reaches_both_training_runs(make_transactions, change):
    """A setting that neither run received would leave both unchanged, and still in agreement."""
    data = prepare(make_transactions(rows=3000))

    usual = compare(*arrays(data), **SETTINGS)
    changed = compare(*arrays(data), **{**SETTINGS, **change})

    assert measures(changed.engine) != measures(usual.engine)
    assert measures(changed.pytorch) != measures(usual.pytorch)


# ------------------------------------------------- the figures the check reports
#
# The tests above trust two numbers: the largest weight difference and the
# largest relative difference. Runs that agree cannot show that those numbers
# are computed properly, since a function that always answered 0 would pass.
# So here they are given models and runs that are known to differ.


def a_pair_of_equal_models():
    rng = np.random.default_rng(3)
    engine_model = MLP(in_features=5, hidden_sizes=[4, 3], rng=rng)
    for parameter in engine_model.parameters():  # biases start at zero; give them values
        parameter.data += rng.normal(size=parameter.data.shape)
    pytorch_model = TorchMLP(in_features=5, hidden_sizes=[4, 3]).double()
    copy_engine_weights(engine_model, pytorch_model)
    return engine_model, pytorch_model


def test_two_models_with_the_same_weights_differ_by_exactly_nothing():
    engine_model, pytorch_model = a_pair_of_equal_models()

    assert largest_weight_difference(engine_model, pytorch_model) == 0.0


@pytest.mark.parametrize("off_by", [0.25, -0.25], ids=["above", "below"])
@pytest.mark.parametrize(
    "which", range(6), ids=lambda i: f"layer{i // 2}_{('weight', 'bias')[i % 2]}"
)
def test_one_value_off_in_any_weight_or_bias_is_found(which, off_by):
    engine_model, pytorch_model = a_pair_of_equal_models()
    layer = list(pytorch_model.linear_layers())[which // 2]
    values = layer.weight if which % 2 == 0 else layer.bias

    with torch.no_grad():
        values.view(-1)[-1] += off_by  # the last value of that one array, nothing else

    assert largest_weight_difference(engine_model, pytorch_model) == pytest.approx(0.25, rel=1e-12)


def an_epoch(train_loss, validation_loss, average_precision=0.5):
    return EpochResult(
        epoch=1,
        train_loss=train_loss,
        validation_loss=validation_loss,
        validation_average_precision=average_precision,
        seconds=0.0,
    )


def test_the_largest_relative_difference_is_worked_out_by_hand():
    result = Parity(
        engine=[an_epoch(1.0, 8.0), an_epoch(2.0, 8.0), an_epoch(4.0, 8.0)],
        pytorch=[an_epoch(1.1, 8.0), an_epoch(3.0, 8.0), an_epoch(4.0, 6.0)],
        largest_weight_difference=0.0,
        largest_weight_change=1.0,
    )

    # Train loss: 0.1 / 1, 1 / 2 and 0 / 4. The largest is one where PyTorch's
    # figure is the higher of the two, so the sign must not matter, and it is
    # measured against the engine's figure (1 / 2), not PyTorch's (1 / 3).
    assert result.largest_relative_difference("train_loss") == pytest.approx(0.5)
    # Each measure is looked at on its own: 2 / 8 in the last epoch.
    assert result.largest_relative_difference("validation_loss") == pytest.approx(0.25)
    assert result.largest_relative_difference("validation_average_precision") == 0.0


def test_two_runs_that_do_differ_are_reported_as_different(make_transactions, monkeypatch):
    """The comparison itself, end to end: it must be able to say 'these two disagree'."""
    data = prepare(make_transactions())
    real_optimizer = parity.make_optimizer

    def twice_the_learning_rate(model, lr, weight_decay):
        return real_optimizer(model, lr=2 * lr, weight_decay=weight_decay)

    # PyTorch alone is given another learning rate, so the two runs part at the first update.
    monkeypatch.setattr(parity, "make_optimizer", twice_the_learning_rate)

    result = compare(*arrays(data), **SETTINGS)

    assert result.largest_weight_difference > 1e-3
    assert result.largest_relative_difference("train_loss") > 1e-4
    with pytest.raises(AssertionError):
        assert_same_run(result)


def test_with_a_learning_rate_of_zero_the_record_says_nothing_moved(make_transactions):
    data = prepare(make_transactions())

    result = compare(*arrays(data), **{**SETTINGS, "lr": 0.0})

    assert result.largest_weight_change == 0.0
    assert result.largest_weight_difference == 0.0


def test_engine_order_batches_are_the_engines_batches_as_tensors():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(10, 3)), rng.integers(0, 2, size=(10, 1)).astype(np.float64)

    ours = list(iterate_minibatches(x, y, 4, np.random.default_rng(5)))
    theirs = list(EngineOrderBatches(x, y, 4, np.random.default_rng(5)))

    assert len(theirs) == len(ours) == 3
    for (x_ours, y_ours), (x_theirs, y_theirs) in zip(ours, theirs, strict=True):
        assert x_theirs.dtype == y_theirs.dtype == torch.float64
        np.testing.assert_array_equal(x_theirs.numpy(), x_ours)
        np.testing.assert_array_equal(y_theirs.numpy(), y_ours)


def test_the_command_prints_the_comparison_and_writes_it_down(csv_file, tmp_path, capsys):
    path, _ = csv_file

    run_dir = tmp_path / "parity"
    result = parity.main(
        ["--data", str(path), "--run-dir", str(run_dir), "--epochs", "3", "--batch-size", "64"]
    )

    assert_same_run(result)
    record = json.loads((tmp_path / "parity" / "parity.json").read_text(encoding="utf-8"))
    assert [epoch["epoch"] for epoch in record["engine"]] == [1, 2, 3]
    assert record["largest_weight_difference"] == result.largest_weight_difference
    assert set(record["largest_relative_difference"]) == {
        "train_loss",
        "validation_loss",
        "validation_average_precision",
    }
    assert record["settings"]["epochs"] == 3
    assert "largest difference in any weight after 3 epochs" in capsys.readouterr().out


def test_the_command_hands_every_flag_and_the_right_rows_to_the_comparison(
    csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    calls = []

    def recording(*parts, **settings):
        calls.append((parts, settings))
        return Parity([an_epoch(1.0, 1.0)], [an_epoch(1.0, 1.0)], 0.0, 1.0)

    monkeypatch.setattr(parity, "compare", recording)
    flags = "--hidden 7 5 --epochs 6 --batch-size 48 --lr 0.02 --weight-decay 0.003"
    flags += " --pos-weight 4 --patience 3 --seed 9"

    parity.main(["--data", str(path), "--run-dir", str(tmp_path / "parity"), *flags.split()])

    [(parts, settings)] = calls
    assert settings == {
        "hidden_sizes": [7, 5],
        "epochs": 6,
        "batch_size": 48,
        "lr": 0.02,
        "weight_decay": 0.003,
        "pos_weight": 4.0,
        "patience": 3,
        "seed": 9,
    }
    # The training and validation parts, in that order. The test part is not handed over.
    data = prepare(load_transactions(path))
    assert len(parts) == 4
    for given, expected in zip(parts, arrays(data), strict=True):
        np.testing.assert_array_equal(given, expected)


def test_the_command_works_the_balanced_class_weight_out_from_the_training_rows(
    csv_file, tmp_path, monkeypatch
):
    path, _ = csv_file
    seen = {}

    def recording(*parts, **settings):
        seen.update(settings)
        return Parity([an_epoch(1.0, 1.0)], [an_epoch(1.0, 1.0)], 0.0, 1.0)

    monkeypatch.setattr(parity, "compare", recording)

    parity.main(["--data", str(path), "--run-dir", str(tmp_path / "p"), "--pos-weight", "balanced"])

    labels = prepare(load_transactions(path)).train.y
    assert seen["pos_weight"] == pytest.approx((labels.size - labels.sum()) / labels.sum())


@pytest.mark.skipif(not REAL_FILE.exists(), reason=f"the dataset file is not at {REAL_FILE}")
def test_on_the_real_transactions_two_epochs_agree():
    data = prepare(load_transactions(REAL_FILE))

    result = compare(
        *arrays(data), hidden_sizes=[32, 16], epochs=2, batch_size=512, lr=1e-3, weight_decay=1e-3
    )

    assert_same_run(result)
