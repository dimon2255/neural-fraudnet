"""The files a PyTorch run writes: a model that reloads as itself, a checkpoint that resumes.

Skipped when PyTorch is not installed.
"""

import pickle
from fractions import Fraction

import numpy as np
import pytest

from fraudnet.data.preprocess import Standardizer
from fraudnet.training import EpochResult

torch = pytest.importorskip("torch")

from fraudnet.pytorch.model import TorchMLP
from fraudnet.pytorch.saving import load_checkpoint, load_model, save_checkpoint, save_model
from fraudnet.pytorch.training import Progress, ShuffledBatches, fit

SETTINGS = {"lr": 0.02, "hidden": [8], "patience": None, "data": "somewhere.csv"}


def rows(count=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(count, 4))
    y = ((x[:, :2] ** 2).sum(axis=1) > 3.0).astype(np.float64).reshape(-1, 1)
    return torch.from_numpy(x).float(), torch.from_numpy(y).float()


def weights_of(model):
    return {name: weights.detach().clone() for name, weights in model.state_dict().items()}


def measures(history):
    return [
        (r.epoch, r.train_loss, r.validation_loss, r.validation_average_precision) for r in history
    ]


# ------------------------------------------------------------------- the model


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_saved_model_reloads_with_its_shape_its_weights_and_its_scaler(tmp_path, dtype):
    rng = np.random.default_rng(0)
    model = TorchMLP(in_features=5, hidden_sizes=[4, 3], generator=torch.Generator().manual_seed(1))
    model = model.to(dtype)
    scaler = Standardizer(mean=rng.normal(size=5), scale=rng.uniform(0.5, 2.0, size=5))
    x = torch.from_numpy(rng.normal(size=(20, 5))).to(dtype)

    save_model(tmp_path / "model.pt", model, scaler)
    # Nothing but the file is handed over: not the sizes, not the precision.
    reloaded, loaded_scaler = load_model(tmp_path / "model.pt")

    assert (reloaded.in_features, reloaded.hidden_sizes, reloaded.dropout) == (5, [4, 3], 0.0)
    assert next(reloaded.parameters()).dtype == dtype
    assert not reloaded.training  # ready to score, not to train
    with torch.no_grad():
        assert torch.equal(reloaded(x), model(x))
    np.testing.assert_array_equal(loaded_scaler.mean, scaler.mean)
    np.testing.assert_array_equal(loaded_scaler.scale, scaler.scale)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no graphics processor here")
def test_a_model_saved_from_the_graphics_processor_reloads_on_the_processor(tmp_path):
    model = TorchMLP(in_features=5, hidden_sizes=[4]).to("cuda")
    scaler = Standardizer(mean=np.zeros(5), scale=np.ones(5))

    save_model(tmp_path / "model.pt", model, scaler)
    reloaded, _ = load_model(tmp_path / "model.pt")

    # The file itself holds processor tensors: opening it must not need a graphics processor.
    stored = torch.load(tmp_path / "model.pt")["weights"]
    assert all(weights.device.type == "cpu" for weights in stored.values())
    assert all(parameter.device.type == "cpu" for parameter in reloaded.parameters())
    for name, weights in reloaded.state_dict().items():
        assert torch.equal(weights, model.state_dict()[name].cpu())


# --------------------------------------------------------------- the checkpoint


class WithDropout(torch.nn.Module):
    """A network that uses PyTorch's own dropout, so its training draws random masks."""

    def __init__(self, generator):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.layers(x)


def fresh(seed, x, y, with_dropout=False):
    """Everything a run consists of, built from a seed, as the training script builds it."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    if with_dropout:
        model = WithDropout(generator)
    else:
        model = TorchMLP(in_features=4, hidden_sizes=[8], generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.98**step)
    state = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "generator": generator}
    return state, ShuffledBatches(x[:400], y[:400], 64, generator)


def train(state, batches, x, y, epochs, **options):
    return fit(
        state["model"],
        state["optimizer"],
        batches,
        x[400:],
        y[400:],
        epochs=epochs,
        scheduler=state["scheduler"],
        **options,
    )


@pytest.mark.parametrize("with_dropout", [False, True], ids=["plain", "with_dropout"])
def test_a_run_resumed_from_a_checkpoint_is_the_run_that_never_stopped(tmp_path, with_dropout):
    x, y = rows()
    path = tmp_path / "checkpoint.pt"

    state, batches = fresh(0, x, y, with_dropout)
    straight = train(state, batches, x, y, epochs=5)

    # The same run, but it ends after two epochs and leaves a checkpoint.
    first_half, batches = fresh(0, x, y, with_dropout)
    train(
        first_half,
        batches,
        x,
        y,
        epochs=2,
        after_epoch=lambda progress: save_checkpoint(
            path, progress=progress, settings=SETTINGS, **first_half
        ),
    )

    # Everything is built again from another seed: only the file may decide what follows.
    second_half, batches = fresh(123, x, y, with_dropout)
    progress = load_checkpoint(path, settings=SETTINGS, **second_half)
    resumed = train(second_half, batches, x, y, epochs=5, progress=progress)

    assert measures(resumed) == measures(straight)
    after_straight, after_resumed = weights_of(state["model"]), weights_of(second_half["model"])
    assert all(torch.equal(after_resumed[name], after_straight[name]) for name in after_straight)
    assert (
        second_half["optimizer"].param_groups[0]["lr"] == state["optimizer"].param_groups[0]["lr"]
    )


def test_a_checkpoint_carries_the_scores_so_far_and_the_best_weights(tmp_path):
    x, y = rows()
    state, _ = fresh(0, x, y)
    best = {name: weights + 1.0 for name, weights in weights_of(state["model"]).items()}
    history = [
        EpochResult(
            epoch=1,
            train_loss=0.5,
            validation_loss=0.4,
            validation_average_precision=0.3,
            seconds=1.5,
        )
    ]

    save_checkpoint(
        tmp_path / "checkpoint.pt",
        progress=Progress(history=history, best_weights=best),
        settings=SETTINGS,
        **state,
    )
    other, _ = fresh(7, x, y)
    progress = load_checkpoint(tmp_path / "checkpoint.pt", settings=SETTINGS, **other)

    assert progress.history == history
    assert all(torch.equal(progress.best_weights[name], best[name]) for name in best)
    # The best weights are kept apart from the current ones, which were restored as well.
    current = weights_of(other["model"])
    assert all(torch.equal(current[name], weights_of(state["model"])[name]) for name in current)


def test_a_checkpoint_written_under_other_settings_is_refused(tmp_path):
    x, y = rows()
    state, _ = fresh(0, x, y)
    save_checkpoint(tmp_path / "checkpoint.pt", progress=Progress(), settings=SETTINGS, **state)

    changed = {**SETTINGS, "lr": 0.5, "patience": 3}
    with pytest.raises(ValueError, match="these differ: lr, patience"):
        load_checkpoint(tmp_path / "checkpoint.pt", settings=changed, **state)


def test_both_files_hold_only_what_the_restricted_loader_accepts(tmp_path):
    x, y = rows()
    state, batches = fresh(0, x, y)
    train(
        state,
        batches,
        x,
        y,
        epochs=1,
        patience=3,  # so that the checkpoint holds best weights too
        after_epoch=lambda progress: save_checkpoint(
            tmp_path / "checkpoint.pt", progress=progress, settings=SETTINGS, **state
        ),
    )
    save_model(
        tmp_path / "model.pt",
        TorchMLP(in_features=4, hidden_sizes=[8]),
        Standardizer(mean=np.zeros(4), scale=np.ones(4)),
    )

    # `weights_only=True` builds tensors and plain values and refuses anything else.
    checkpoint = torch.load(tmp_path / "checkpoint.pt", weights_only=True)
    model_file = torch.load(tmp_path / "model.pt", weights_only=True)

    assert checkpoint["best_weights"] is not None
    assert model_file["architecture"] == {"in_features": 4, "hidden_sizes": [8], "dropout": 0.0}


def test_both_loaders_refuse_a_file_that_holds_any_other_kind_of_object(tmp_path):
    """Rebuilding an arbitrary object means running code named in the file. The loaders must not."""
    x, y = rows()
    state, _ = fresh(0, x, y)
    save_checkpoint(tmp_path / "checkpoint.pt", progress=Progress(), settings=SETTINGS, **state)
    save_model(
        tmp_path / "model.pt", state["model"], Standardizer(mean=np.zeros(4), scale=np.ones(4))
    )
    load_model(tmp_path / "model.pt")  # both open as they are
    load_checkpoint(tmp_path / "checkpoint.pt", settings=SETTINGS, **state)

    for name in ("checkpoint.pt", "model.pt"):
        content = torch.load(tmp_path / name, weights_only=True)
        content["extra"] = Fraction(1, 3)  # harmless, but neither a tensor nor a plain value
        torch.save(content, tmp_path / name)

    with pytest.raises(pickle.UnpicklingError, match="Fraction"):
        load_model(tmp_path / "model.pt")
    with pytest.raises(pickle.UnpicklingError, match="Fraction"):
        load_checkpoint(tmp_path / "checkpoint.pt", settings=SETTINGS, **state)


def test_a_failed_write_leaves_the_previous_checkpoint_in_place(tmp_path, monkeypatch):
    x, y = rows()
    state, _ = fresh(0, x, y)
    path = tmp_path / "checkpoint.pt"
    one_epoch = Progress(history=[EpochResult(1, 0.5, 0.4, 0.3, 1.5)])
    save_checkpoint(path, progress=one_epoch, settings=SETTINGS, **state)
    assert [file.name for file in tmp_path.iterdir()] == ["checkpoint.pt"]  # no partial file left

    real_save = torch.save

    def write_half_then_fail(obj, target):
        real_save({"half": "a file"}, target)
        raise OSError("disk full")

    monkeypatch.setattr("torch.save", write_half_then_fail)
    with pytest.raises(OSError, match="disk full"):
        save_checkpoint(path, progress=Progress(), settings=SETTINGS, **state)
    monkeypatch.undo()

    assert load_checkpoint(path, settings=SETTINGS, **state).history == one_epoch.history
