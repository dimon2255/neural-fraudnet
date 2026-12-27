"""What the two training scripts have in common.

`train_engine` trains the from-scratch network and `train_torch` trains the
PyTorch one. Everything that does not depend on which network is trained is
written once, here: the shared command-line flags, the class-weight setting,
and the summary that becomes `metrics.json`. The two scripts then differ only
where the implementations differ, and their `metrics.json` files have the same
layout, so two runs can be compared key for key.

Nothing here imports PyTorch.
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
from .metrics import ConfusionCounts
from .training import EpochResult

__all__ = [
    "EPOCH_HEADER",
    "add_shared_arguments",
    "describe_data",
    "describe_validation",
    "kept_epoch",
    "load_data",
    "print_data",
    "print_epoch",
    "print_result",
    "remove_summary",
    "resolve_pos_weight",
    "settings_of",
    "summarise",
    "write_summary",
]

EPOCH_HEADER = "epoch  train loss    val loss      val AP  seconds"


def add_shared_arguments(parser: argparse.ArgumentParser, run_dir: Path) -> None:
    """Add the flags both training scripts understand. `run_dir` is the default run folder."""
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
    parser.add_argument("--run-dir", type=Path, default=run_dir)


def load_data(args: argparse.Namespace) -> PreparedData:
    """Read the dataset file named by `--data` and prepare it for training."""
    if not args.data.exists():
        raise SystemExit(
            f"{args.data} not found. Run `python -m fraudnet.data.creditcard` to download it."
        )
    return prepare(load_transactions(args.data), time_of_day=args.time_of_day)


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


def settings_of(args: argparse.Namespace) -> dict:
    """The command-line settings as plain values that can be written to a file."""
    return {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }


def kept_epoch(history: Sequence[EpochResult], patience: int | None) -> EpochResult:
    """The epoch whose weights the model holds when training ends.

    Without patience that is the last epoch. With it, the best validation
    epoch, and the first of them if several tie.
    """
    if patience is None:
        return history[-1]
    return max(history, key=lambda result: result.validation_average_precision)


def print_data(data: PreparedData) -> None:
    """Print the size of each part. Only the row count of the test part is read."""
    for name, part in (("train", data.train), ("validation", data.validation)):
        print(f"{name:>10}: {part.rows:>7,} rows, {part.frauds:>3} frauds")
    print(f"     test: {data.test.rows:>7,} rows, held back and not used here")


def print_epoch(result: EpochResult) -> None:
    print(
        f"{result.epoch:>5}  {result.train_loss:>10.5f}  {result.validation_loss:>10.5f}  "
        f"{result.validation_average_precision:>10.4f}  {result.seconds:>7.2f}"
    )


def print_result(kept: EpochResult, at_half: ConfusionCounts, validation: Part) -> None:
    print(
        f"kept epoch {kept.epoch}: validation average precision "
        f"{kept.validation_average_precision:.4f} "
        f"(a random ranking scores about {validation.frauds / validation.rows:.4f})"
    )
    print(
        f"flagging at probability 0.5: {at_half.true_positives} of {validation.frauds} "
        f"validation frauds caught, {at_half.false_positives} false alarms"
    )


def _describe(part: Part) -> dict:
    return {
        "rows": part.rows,
        "frauds": part.frauds,
        "fraud_rate": part.frauds / part.rows,
    }


def describe_data(data: PreparedData) -> dict:
    """The size of each part, as every run's summary records it.

    Of the test part only the row count is read: training does not use it.
    """
    return {
        "train": _describe(data.train),
        "validation": _describe(data.validation),
        "test": {"rows": data.test.rows, "used": False},
    }


def describe_validation(average_precision: float, loss: float, at_half: ConfusionCounts) -> dict:
    """The validation figures of the model a run saved, as every run's summary records them."""
    return {
        "average_precision": average_precision,
        "loss": loss,
        "at_probability_0.5": {
            **asdict(at_half),
            # Precision is undefined when nothing was flagged; JSON has no NaN.
            "precision": None if np.isnan(at_half.precision) else at_half.precision,
            "recall": at_half.recall,
        },
    }


def summarise(
    args: argparse.Namespace,
    data: PreparedData,
    pos_weight: float,
    history: Sequence[EpochResult],
    kept: EpochResult,
    at_half: ConfusionCounts,
    implementation: dict,
) -> dict:
    """The content of `metrics.json`: what was run, on what, and what came out.

    `at_half` holds the counts of the kept model at a probability of 0.5.
    `implementation` says which network was trained, so a reader of the file
    can tell an engine run from a PyTorch run.
    """
    return {
        "implementation": implementation,
        "settings": settings_of(args),
        "pos_weight": pos_weight,
        "features": list(data.feature_names),
        "data": describe_data(data),
        "history": [asdict(result) for result in history],
        "kept_epoch": kept.epoch,
        "validation": describe_validation(
            kept.validation_average_precision, kept.validation_loss, at_half
        ),
    }


def remove_summary(run_dir: Path) -> None:
    """Remove the `metrics.json` an earlier run left in the folder. Creates the folder if needed.

    `metrics.json` has to describe the model saved beside it, so a finished
    run writes its files in three steps, in this order:

    1. `remove_summary`: the earlier run's summary goes,
    2. the model file is replaced,
    3. `write_summary`: the new summary is written.

    If the run fails between two of these steps, the folder holds a model and
    no summary. At no moment does it hold a summary of another model.

    Call this as late as possible, just before the model is saved. A run that
    fails earlier, while training, then leaves the earlier run's model and its
    summary as they were, and they still belong together.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").unlink(missing_ok=True)


def write_summary(run_dir: Path, summary: dict) -> Path:
    """Write the summary to `metrics.json` in the run folder, creating the folder if needed.

    Call it after the model file is written, never before (see `remove_summary`).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return path
