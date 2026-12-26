"""Train the from-scratch network on the credit card data.

    python -m fraudnet.data.creditcard           # once: download and verify the file
    python -m fraudnet.train_engine              # train with the defaults
    python -m fraudnet.train_engine --hidden     # no hidden layer: the linear control

Each run prints one line per epoch and writes two files to its run folder:
`metrics.json` (settings, data summary and every epoch's measurements) and
`model.npz` (the weights and the scaler). The same seed gives the same run.

Only the training and validation parts of the data are used here. The test
part is split off and left alone until the evaluation milestone, so that the
choices made while training cannot be tuned to it.

`train_torch` is the same script for the PyTorch network. The parts the two
have in common are in `runs.py`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .data.pipeline import PreparedData
from .data.preprocess import Standardizer
from .engine import MLP, Adam, Module
from .metrics import confusion_counts
from .runs import (
    EPOCH_HEADER,
    add_shared_arguments,
    kept_epoch,
    load_data,
    print_data,
    print_epoch,
    print_result,
    remove_summary,
    resolve_pos_weight,
    summarise,
    write_summary,
)
from .training import fit, predict_logits

__all__ = ["load_model", "main", "parse_args", "resolve_pos_weight", "save_model", "train"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_shared_arguments(parser, run_dir=Path("runs") / "engine")
    return parser.parse_args(argv)


def save_model(path: Path, model: Module, standardizer: Standardizer) -> None:
    """Write the weights and the scaler that goes with them to one .npz file."""
    arrays = {f"parameter_{i}": p.data for i, p in enumerate(model.parameters())}
    np.savez(path, mean=standardizer.mean, scale=standardizer.scale, **arrays)


def load_model(path: Path, model: Module) -> Standardizer:
    """Fill `model` with saved weights and return the scaler saved with them.

    `model` must have the architecture the weights were saved from.
    """
    with np.load(path) as saved:
        parameters = model.parameters()
        names = [f"parameter_{i}" for i in range(len(parameters))]
        if sorted(names) != sorted(name for name in saved.files if name.startswith("parameter_")):
            raise ValueError(f"{path} does not hold weights for a model with this many layers")
        for parameter, name in zip(parameters, names, strict=True):
            if saved[name].shape != parameter.data.shape:
                raise ValueError(
                    f"{path}: {name} has shape {saved[name].shape}, "
                    f"but the model expects {parameter.data.shape}"
                )
            parameter.data = saved[name].astype(np.float64)
        return Standardizer(mean=saved["mean"], scale=saved["scale"])


def train(args: argparse.Namespace, data: PreparedData | None = None) -> dict:
    """Run one training and return its summary, the content of metrics.json."""
    if data is None:
        data = load_data(args)
    train_part, validation = data.train, data.validation
    pos_weight = resolve_pos_weight(args.pos_weight, train_part.y)

    print_data(data)
    print(f"pos_weight {pos_weight:.4g}, seed {args.seed}, hidden layers {list(args.hidden)}")
    print(EPOCH_HEADER)

    # One generator, in a fixed order of use: first the starting weights, then
    # the shuffling of every epoch. That order is what makes a seed reproduce a run.
    rng = np.random.default_rng(args.seed)
    model = MLP(in_features=train_part.x.shape[1], hidden_sizes=args.hidden, rng=rng)
    history = fit(
        model,
        Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay),
        train_part.x,
        train_part.y,
        validation.x,
        validation.y,
        epochs=args.epochs,
        batch_size=args.batch_size,
        rng=rng,
        pos_weight=pos_weight,
        patience=args.patience,
        report=print_epoch,
    )

    # Without patience the model holds the last epoch's weights; with it, the best epoch's.
    kept = kept_epoch(history, args.patience)
    # A logit of 0 is a probability of 0.5: the cut a classifier uses by default.
    at_half = confusion_counts(validation.y, predict_logits(model, validation.x), threshold=0.0)
    print_result(kept, at_half, validation)

    summary = summarise(
        args,
        data,
        pos_weight,
        history,
        kept,
        at_half,
        implementation={"name": "engine", "precision": "float64"},
    )
    # In this order the folder never holds a summary of another model: the earlier
    # run's summary goes, then the model is replaced, then the new summary is written.
    remove_summary(args.run_dir)
    save_model(args.run_dir / "model.npz", model, data.standardizer)
    metrics_path = write_summary(args.run_dir, summary)
    print(f"wrote {metrics_path} and {args.run_dir / 'model.npz'}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
