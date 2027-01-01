"""Train the tree baseline on the credit card data.

    python -m fraudnet.data.creditcard           # once: download and verify the file
    pip install -e ".[trees]"                    # once: scikit-learn
    python -m fraudnet.train_trees               # train with the defaults

A neural network is not the obvious tool for a table of numbers. The usual
first choice is gradient-boosted trees, and a network that cannot beat them
has not earned its place. This script trains that opponent on the same rows
and the same features as the network, so the two can be measured side by side.

How it works, in short. A decision tree asks a series of yes-or-no questions
about one feature at a time ("is V14 below -2.1?") and ends in a leaf that
holds a number. One small tree is a weak model. Boosting builds many of them
in a row, each one fitted to the mistakes the trees before it still make, and
the model's score is the sum of the leaves a row lands in. That sum is a
logit, as the network's output is.

The model is scikit-learn's `HistGradientBoostingClassifier`. Its defaults
are kept, with two exceptions that matter: early stopping is off, and large
leaf values are penalised (`--l2`). See `build_model` for both.

Each run writes two files to its run folder: `metrics.json` and `model.pkl`.
Nothing in the training is random, so there is no seed: the same data gives
the same model. Only the training and validation parts are used here.

This script and `score_trees` are the only places that import scikit-learn.
"""

from __future__ import annotations

import argparse
import pickle
import time
import warnings
from collections.abc import Sequence
from pathlib import Path

import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import InconsistentVersionWarning

from .data.creditcard import DEFAULT_PATH, sha256_of
from .data.pipeline import PreparedData
from .data.preprocess import Standardizer
from .evaluation.calibration import log_loss
from .metrics import average_precision, confusion_counts
from .runs import (
    describe_data,
    describe_validation,
    load_data,
    print_data,
    remove_summary,
    settings_of,
    write_summary,
)

__all__ = ["build_model", "load_model", "main", "parse_args", "save_model", "train"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_PATH, help="the dataset CSV")
    parser.add_argument(
        "--trees", type=int, default=100, help="how many trees are built, one after another"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.1,
        help="how much of each new tree is added to the model",
    )
    parser.add_argument("--leaves", type=int, default=31, help="the most leaves one tree may have")
    parser.add_argument(
        "--l2",
        type=float,
        default=1.0,
        help="penalty on large leaf values; without it the model breaks down on this data",
    )
    parser.add_argument(
        "--min-leaf-rows", type=int, default=20, help="the fewest training rows a leaf may hold"
    )
    parser.add_argument(
        "--time-of-day", action="store_true", help="add time-of-day features (exercise 3)"
    )
    parser.add_argument("--run-dir", type=Path, default=Path("runs") / "trees")
    return parser.parse_args(argv)


def build_model(args: argparse.Namespace) -> HistGradientBoostingClassifier:
    """The untrained model for these settings.

    Two settings are fixed here and are not flags.

    Early stopping is off. Left on, scikit-learn holds back a random tenth of
    the training rows and stops when the loss on them stops improving. A
    random tenth mixes the hours of the day, which is the kind of split this
    project avoids, and it made the result depend on a seed: 0.68 with one
    and 0.52 with another (docs/adr/005). With it off, every tree asked for
    is built and nothing is random.

    `random_state` is set all the same, so that a setting which does draw at
    random would do so repeatably.

    The one flag with a changed default is `--l2`, from 0 to 1. A leaf's value is
    a sum over its rows divided by a measure of how unsure the model still is
    about them. In a leaf of rows the model is already sure about, that
    divisor is close to zero and the value can become enormous; with one
    fraud in 500 rows, there are many such leaves. The penalty is added to
    the divisor and keeps it away from zero. Without it, validation average
    precision was 0.45, and with it 0.83.
    """
    return HistGradientBoostingClassifier(
        max_iter=args.trees,
        learning_rate=args.learning_rate,
        max_leaf_nodes=args.leaves,
        l2_regularization=args.l2,
        min_samples_leaf=args.min_leaf_rows,
        early_stopping=False,
        random_state=0,
    )


def save_model(
    path: Path, model: HistGradientBoostingClassifier, standardizer: Standardizer
) -> None:
    """Write the model and the scaler of its training rows to one file.

    scikit-learn has no file format of its own, so this is a pickle: Python's
    general way of writing objects to a file. The file is written under a
    second name and then renamed, so a crash never leaves half a file at `path`.
    """
    saved = {"model": model, "mean": standardizer.mean, "scale": standardizer.scale}
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file:
        pickle.dump(saved, file, protocol=pickle.HIGHEST_PROTOCOL)
    partial.replace(path)


def load_model(path: Path, sha256: str) -> tuple[HistGradientBoostingClassifier, Standardizer]:
    """Open a saved model, but only if it is the file whose SHA-256 is given.

    Opening a pickle runs code found in the file. That is how pickle works,
    and it is why `fraudnet.pytorch.saving` avoids it. Here it cannot be
    avoided, so the file is opened only when its bytes are the ones the
    training script wrote: the run's `metrics.json` records their SHA-256,
    and a file that differs is refused unopened.

    That protects against a file that was swapped or damaged. It does not
    make it safe to open a run folder someone else gave you: whoever can
    replace the model can replace `metrics.json` too.

    A model saved by another version of scikit-learn is refused as well.
    scikit-learn does not promise that such a model opens correctly.
    """
    actual = sha256_of(path)
    if actual != sha256:
        raise ValueError(
            f"{path} is not the file the training run wrote: its SHA-256 is {actual}, "
            f"and the run recorded {sha256}. It was not opened."
        )
    with path.open("rb") as file, warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            saved = pickle.load(file)
        except InconsistentVersionWarning as warning:
            raise ValueError(
                f"{path} was saved by scikit-learn {warning.original_sklearn_version}, and this "
                f"is scikit-learn {sklearn.__version__}. Train the model again."
            ) from None
    return saved["model"], Standardizer(mean=saved["mean"], scale=saved["scale"])


def train(args: argparse.Namespace, data: PreparedData | None = None) -> dict:
    """Run one training and return its summary, the content of metrics.json."""
    if data is None:
        data = load_data(args)
    train_part, validation = data.train, data.validation

    print_data(data)
    print(
        f"{args.trees} trees of up to {args.leaves} leaves, learning rate {args.learning_rate:g}, "
        f"l2 {args.l2:g}"
    )
    started = time.perf_counter()
    # The features are the scaled ones the network gets. A tree only asks
    # whether a value is above or below a cut, so scaling changes nothing for
    # it; using the same arrays keeps the two models on one pipeline.
    model = build_model(args).fit(train_part.x, train_part.y.reshape(-1))
    seconds = time.perf_counter() - started

    # The raw score of a boosted-tree classifier is a logit, like the network's output.
    logits = model.decision_function(validation.x)
    labels = validation.y.reshape(-1)
    at_half = confusion_counts(labels, logits, threshold=0.0)
    score, loss = average_precision(labels, logits), log_loss(labels, logits)
    print(
        f"trained in {seconds:.1f} seconds: validation average precision {score:.4f} "
        f"(a random ranking scores about {validation.frauds / validation.rows:.4f}), "
        f"validation loss {loss:.5f}"
    )
    print(
        f"flagging at probability 0.5: {at_half.true_positives} of {validation.frauds} "
        f"validation frauds caught, {at_half.false_positives} false alarms"
    )

    # In this order the folder never holds a summary of another model: the earlier
    # run's summary goes, then the model is replaced, then the new summary is written.
    model_path = args.run_dir / "model.pkl"
    remove_summary(args.run_dir)
    save_model(model_path, model, data.standardizer)
    summary = {
        "implementation": {
            "name": "trees",
            "library": "scikit-learn",
            "version": sklearn.__version__,
        },
        "settings": settings_of(args),
        "features": list(data.feature_names),
        "data": describe_data(data),
        "seconds": seconds,
        # What `load_model` checks before it opens the file.
        "model_sha256": sha256_of(model_path),
        "validation": describe_validation(score, loss, at_half),
    }
    metrics_path = write_summary(args.run_dir, summary)
    print(f"wrote {metrics_path} and {model_path}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
