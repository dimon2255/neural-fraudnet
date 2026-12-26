"""Do the two implementations train the same network? Run both and compare.

    python -m fraudnet.pytorch.parity            # 20 epochs on the real data
    python -m fraudnet.pytorch.parity --epochs 5

Milestone 1 compares the engine with PyTorch one operation and one optimiser
step at a time. This compares whole training runs. Both networks start from
the same weights and are given the same batches in the same order, and each
is trained by its own loop: the engine by `fraudnet.training.fit`, PyTorch by
`fraudnet.pytorch.training.fit`. If the two implementations compute the same
thing, every epoch's measurements and the final weights must agree to within
rounding.

PyTorch runs in 64-bit here, like the engine. In 32-bit the two drift apart
within a few epochs, which says something about precision and nothing about
correctness.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ..data.batches import iterate_minibatches
from ..engine import MLP, Adam
from ..runs import add_shared_arguments, load_data, print_data, resolve_pos_weight, settings_of
from ..training import EpochResult
from ..training import fit as fit_engine
from .model import TorchMLP, copy_engine_weights
from .training import Batch, make_optimizer
from .training import fit as fit_pytorch

__all__ = [
    "EngineOrderBatches",
    "Parity",
    "compare",
    "largest_weight_difference",
    "main",
    "parse_args",
]

_MEASURES = ("train_loss", "validation_loss", "validation_average_precision")


class EngineOrderBatches:
    """The engine's batches, handed to PyTorch: the same rows in the same order.

    The engine shuffles with a NumPy generator. Iterating here runs that same
    shuffle and turns each batch into tensors, so a PyTorch model trained on
    these batches sees exactly what the engine's model sees.
    """

    def __init__(
        self, x: np.ndarray, y: np.ndarray, batch_size: int, rng: np.random.Generator
    ) -> None:
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.rng = rng

    def __iter__(self) -> Iterator[Batch]:
        for x_batch, y_batch in iterate_minibatches(self.x, self.y, self.batch_size, self.rng):
            yield torch.from_numpy(x_batch), torch.from_numpy(y_batch)


@dataclass(frozen=True)
class Parity:
    """Two training runs side by side, and how far apart they ended."""

    engine: list[EpochResult]
    pytorch: list[EpochResult]
    # The largest absolute difference in any weight or bias after the last epoch.
    largest_weight_difference: float
    # How far the weights moved while training, to show the comparison is not of two idle models.
    largest_weight_change: float

    def largest_relative_difference(self, measure: str) -> float:
        """The largest relative difference in one measure, over all epochs."""
        return max(
            abs(getattr(ours, measure) - getattr(theirs, measure)) / abs(getattr(ours, measure))
            for ours, theirs in zip(self.engine, self.pytorch, strict=True)
        )


def largest_weight_difference(engine_model: MLP, pytorch_model: TorchMLP) -> float:
    """The largest absolute difference between the two models, in any weight or bias.

    Every layer is compared, weights and biases alike: two networks that agree
    only in their last layer are still two different networks.
    """
    ours = engine_model.parameters()  # weight, bias, weight, bias, ... from the first layer on
    largest = 0.0
    for layer, weight, bias in zip(
        pytorch_model.linear_layers(), ours[0::2], ours[1::2], strict=True
    ):
        # PyTorch stores a weight as (outputs, inputs): transpose it back to compare.
        largest = max(
            largest,
            float(np.abs(layer.weight.detach().numpy().T - weight.data).max()),
            float(np.abs(layer.bias.detach().numpy() - bias.data).max()),
        )
    return largest


def compare(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    hidden_sizes: Sequence[int],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    pos_weight: float = 1.0,
    patience: int | None = None,
    seed: int = 0,
) -> Parity:
    """Train both implementations from the same weights on the same batches."""
    rng = np.random.default_rng(seed)
    engine_model = MLP(in_features=x_train.shape[1], hidden_sizes=hidden_sizes, rng=rng)
    start = [parameter.data.copy() for parameter in engine_model.parameters()]

    # 64-bit and on the processor, like the engine.
    pytorch_model = TorchMLP(in_features=x_train.shape[1], hidden_sizes=hidden_sizes).double()
    copy_engine_weights(engine_model, pytorch_model)
    # A copy of the generator as it is now, after the starting weights were
    # drawn, shuffles the rows exactly as the engine's own run will.
    batches = EngineOrderBatches(x_train, y_train, batch_size, copy.deepcopy(rng))

    engine_history = fit_engine(
        engine_model,
        Adam(engine_model.parameters(), lr=lr, weight_decay=weight_decay),
        x_train,
        y_train,
        x_validation,
        y_validation,
        epochs=epochs,
        batch_size=batch_size,
        rng=rng,
        pos_weight=pos_weight,
        patience=patience,
    )
    pytorch_history = fit_pytorch(
        pytorch_model,
        make_optimizer(pytorch_model, lr=lr, weight_decay=weight_decay),
        batches,
        torch.from_numpy(x_validation),
        torch.from_numpy(y_validation),
        epochs=epochs,
        pos_weight=pos_weight,
        patience=patience,
    )

    change = max(
        float(np.abs(parameter.data - before).max())
        for parameter, before in zip(engine_model.parameters(), start, strict=True)
    )
    return Parity(
        engine_history,
        pytorch_history,
        largest_weight_difference(engine_model, pytorch_model),
        change,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_shared_arguments(parser, run_dir=Path("runs") / "parity")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Parity:
    args = parse_args(argv)
    data = load_data(args)
    pos_weight = resolve_pos_weight(args.pos_weight, data.train.y)
    print_data(data)

    parity = compare(
        data.train.x,
        data.train.y,
        data.validation.x,
        data.validation.y,
        hidden_sizes=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        pos_weight=pos_weight,
        patience=args.patience,
        seed=args.seed,
    )

    print(
        "epoch  train loss, engine  train loss, PyTorch  difference  "
        "val AP, engine  val AP, PyTorch"
    )
    for ours, theirs in zip(parity.engine, parity.pytorch, strict=True):
        print(
            f"{ours.epoch:>5}  {ours.train_loss:>18.15f}  {theirs.train_loss:>19.15f}  "
            f"{abs(ours.train_loss - theirs.train_loss):>10.1e}  "
            f"{ours.validation_average_precision:>14.12f}  "
            f"{theirs.validation_average_precision:>15.12f}"
        )
    for measure in _MEASURES:
        print(
            f"largest relative difference in {measure.replace('_', ' ')}: "
            f"{parity.largest_relative_difference(measure):.1e}"
        )
    print(
        f"largest difference in any weight after {len(parity.engine)} epochs: "
        f"{parity.largest_weight_difference:.1e} "
        f"(training moved the weights by up to {parity.largest_weight_change:.2f})"
    )

    args.run_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "settings": settings_of(args),
        "engine": [asdict(result) for result in parity.engine],
        "pytorch": [asdict(result) for result in parity.pytorch],
        "largest_relative_difference": {
            measure: parity.largest_relative_difference(measure) for measure in _MEASURES
        },
        "largest_weight_difference": parity.largest_weight_difference,
        "largest_weight_change": parity.largest_weight_change,
    }
    path = args.run_dir / "parity.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return parity


if __name__ == "__main__":
    main()
