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
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .data.creditcard import DEFAULT_PATH, load_transactions
from .data.pipeline import Part, PreparedData, prepare
from .data.preprocess import Standardizer
from .engine import MLP, Adam, Module
from .metrics import confusion_counts
from .training import EpochResult, fit, predict_logits

__all__ = ["load_model", "main", "parse_args", "resolve_pos_weight", "save_model", "train"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH, help="the dataset CSV")
    parser.add_argument(
        "--hidden",
        type=int,
        nargs="*",
        default=[32, 16],
        help="hidden layer sizes; give none for a single linear layer",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="L2 penalty that pulls weights towards zero, to limit overfitting",
    )
    parser.add_argument(
        "--pos-weight",
        default="1",
        help="weight of a fraud in the loss: a number, or 'balanced' for genuine rows per fraud",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--time-of-day", action="store_true", help="add time-of-day features (exercise 3)"
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="stop after this many epochs without improvement (exercise 4)",
    )
    parser.add_argument("--run-dir", type=Path, default=Path("runs") / "engine")
    return parser.parse_args(argv)


def resolve_pos_weight(setting: str, y_train: np.ndarray) -> float:
    """Turn the --pos-weight setting into a number, using the training labels only.

    'balanced' is the number of genuine rows per fraud, which makes the frauds
    weigh as much in total as the genuine rows.
    """
    if setting == "balanced":
        frauds = float(y_train.sum())
        if frauds == 0:
            raise ValueError("'balanced' needs at least one fraud in the training rows")
        return (y_train.size - frauds) / frauds
    weight = float(setting)
    if weight <= 0:
        raise ValueError(f"pos_weight must be positive, got {weight}")
    return weight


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


def _describe(part: Part) -> dict:
    return {
        "rows": part.rows,
        "frauds": part.frauds,
        "fraud_rate": part.frauds / part.rows,
    }


def _print_epoch(result: EpochResult) -> None:
    print(
        f"{result.epoch:>5}  {result.train_loss:>10.5f}  {result.validation_loss:>10.5f}  "
        f"{result.validation_average_precision:>10.4f}  {result.seconds:>7.2f}"
    )


def train(args: argparse.Namespace, data: PreparedData | None = None) -> dict:
    """Run one training and return its summary, the content of metrics.json."""
    if data is None:
        if not args.data.exists():
            raise SystemExit(
                f"{args.data} not found. Run `python -m fraudnet.data.creditcard` to download it."
            )
        data = prepare(load_transactions(args.data), time_of_day=args.time_of_day)
    train_part, validation = data.train, data.validation
    pos_weight = resolve_pos_weight(args.pos_weight, train_part.y)

    for name, part in (("train", train_part), ("validation", validation)):
        print(f"{name:>10}: {part.rows:>7,} rows, {part.frauds:>3} frauds")
    print(f"     test: {data.test.rows:>7,} rows, held back and not used here")
    print(f"pos_weight {pos_weight:.4g}, seed {args.seed}, hidden layers {list(args.hidden)}")
    print("epoch  train loss    val loss      val AP  seconds")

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
        report=_print_epoch,
    )

    # Without patience the model holds the last epoch's weights; with it, the best epoch's.
    kept = history[-1]
    if args.patience is not None:
        kept = max(history, key=lambda r: r.validation_average_precision)
    # A logit of 0 is a probability of 0.5: the cut a classifier uses by default.
    at_half = confusion_counts(validation.y, predict_logits(model, validation.x), threshold=0.0)

    print(
        f"kept epoch {kept.epoch}: validation average precision "
        f"{kept.validation_average_precision:.4f} "
        f"(a random ranking scores about {validation.frauds / validation.rows:.4f})"
    )
    print(
        f"flagging at probability 0.5: {at_half.true_positives} of {validation.frauds} "
        f"validation frauds caught, {at_half.false_positives} false alarms"
    )

    summary = {
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "pos_weight": pos_weight,
        "features": list(data.feature_names),
        "data": {
            "train": _describe(train_part),
            "validation": _describe(validation),
            "test": {"rows": data.test.rows, "used": False},
        },
        "history": [asdict(result) for result in history],
        "kept_epoch": kept.epoch,
        "validation": {
            "average_precision": kept.validation_average_precision,
            "loss": kept.validation_loss,
            "at_probability_0.5": {
                **asdict(at_half),
                # Precision is undefined when nothing was flagged; JSON has no NaN.
                "precision": None if np.isnan(at_half.precision) else at_half.precision,
                "recall": at_half.recall,
            },
        },
    }

    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_model(args.run_dir / "model.npz", model, data.standardizer)
    print(f"wrote {args.run_dir / 'metrics.json'} and {args.run_dir / 'model.npz'}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
