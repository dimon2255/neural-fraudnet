"""The two files a PyTorch run writes besides its measurements.

`model.pt` is what the run delivers: the weights the run kept, the scaler
that goes with them, and enough about the architecture to rebuild the network
without being told its shape.

`checkpoint.pt` is what the run needs in order to continue: everything that
carries over from one epoch to the next. It is rewritten after every epoch.

Both hold only tensors and plain Python values (numbers, strings, lists and
dictionaries). `torch.load` can then stay in its restricted mode, which
rebuilds those and nothing else. Loading a file that holds arbitrary Python
objects means running code found in the file, and that mode exists to avoid it.
Both loaders here ask for it by name (`weights_only=True`) and do not rely on
it being the default, which it has been only since PyTorch 2.6.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from ..data.preprocess import Standardizer
from ..training import EpochResult
from .model import TorchMLP
from .training import Progress

__all__ = ["load_checkpoint", "load_model", "save_checkpoint", "save_model"]

_PRECISIONS = {"float32": torch.float32, "float64": torch.float64}


def _precision_of(model: torch.nn.Module) -> str:
    dtype = next(model.parameters()).dtype
    for name, known in _PRECISIONS.items():
        if dtype == known:
            return name
    raise ValueError(f"a model in {dtype} cannot be saved; use float32 or float64")


def _write(state: dict, path: Path) -> None:
    """Write to a second file and rename it, so a crash never leaves half a file at `path`."""
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    partial.replace(path)


def save_model(path: Path, model: TorchMLP, standardizer: Standardizer) -> None:
    """Write the weights, the architecture and the scaler to one file."""
    state = {
        "architecture": {
            "in_features": model.in_features,
            "hidden_sizes": model.hidden_sizes,
            "dropout": model.dropout,
        },
        "precision": _precision_of(model),
        # Moved to the processor, so the file opens on a machine without a graphics processor.
        "weights": {name: weights.detach().cpu() for name, weights in model.state_dict().items()},
        "mean": torch.from_numpy(standardizer.mean),
        "scale": torch.from_numpy(standardizer.scale),
    }
    _write(state, path)


def load_model(path: Path) -> tuple[TorchMLP, Standardizer]:
    """Rebuild a saved model and return it with the scaler saved beside it.

    The model comes back on the processor, in the precision it was saved in,
    and in evaluation mode, ready to score rows.
    """
    saved = torch.load(path, weights_only=True)
    model = TorchMLP(**saved["architecture"]).to(_PRECISIONS[saved["precision"]])
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, Standardizer(mean=saved["mean"].numpy(), scale=saved["scale"].numpy())


def _on_graphics_processor(model: torch.nn.Module) -> bool:
    return next(model.parameters()).device.type == "cuda"


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    generator: torch.Generator,
    progress: Progress,
    settings: dict,
) -> None:
    """Write everything a run needs in order to continue after its last finished epoch.

    The weights alone are not enough. Adam keeps two running averages per
    weight, and a run that restarted them from zero would take different
    steps. The random generators decide the next epoch's shuffle and the next
    dropout masks. A schedule has a position. Early stopping needs the scores
    so far and the best weights seen. All of it is stored, so that a resumed
    run is the same run.
    """
    state = {
        "settings": settings,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "shuffle_generator": generator.get_state(),
        "global_generator": torch.get_rng_state(),
        "graphics_generators": (
            torch.cuda.get_rng_state_all() if _on_graphics_processor(model) else []
        ),
        "history": [asdict(result) for result in progress.history],
        "best_weights": progress.best_weights,
    }
    _write(state, path)


def load_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    generator: torch.Generator,
    settings: dict,
) -> Progress:
    """Put a run back where its checkpoint left it, and return its progress.

    `model`, `optimizer`, `scheduler` and `generator` are freshly built for
    the same settings; this fills them with the saved state. A checkpoint
    written under other settings is refused, because continuing it would give
    a run that neither set of settings describes.
    """
    saved = torch.load(path, weights_only=True)
    if saved["settings"] != settings:
        changed = sorted(
            key
            for key in saved["settings"].keys() | settings.keys()
            if saved["settings"].get(key) != settings.get(key)
        )
        raise ValueError(
            f"{path} was written by a run with other settings; these differ: {', '.join(changed)}"
        )

    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(saved["scheduler"])
    generator.set_state(saved["shuffle_generator"])
    torch.set_rng_state(saved["global_generator"])
    if saved["graphics_generators"]:
        torch.cuda.set_rng_state_all(saved["graphics_generators"])
    return Progress(
        history=[EpochResult(**result) for result in saved["history"]],
        best_weights=saved["best_weights"],
    )
