"""Score one part of the data with a model trained by `train_trees`.

    python -m fraudnet.score_trees                           # the validation part of runs/trees
    python -m fraudnet.score_trees --run-dir runs/other      # another run

This is `score_engine` for the tree baseline: it writes the same
`scores-validation.npz`, which `fraudnet.evaluate` turns into measurements.
`--part test` scores the test part instead, and is refused until the
validation part has been evaluated.

What the scoring scripts share is in `scoring.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .data.pipeline import PreparedData
from .data.preprocess import Standardizer
from .scoring import Predict, parse_args, score
from .train_trees import load_model

__all__ = ["load", "main"]


def load(model_path: Path, summary: dict) -> tuple[Predict, Standardizer]:
    """Open the run's model, if it is the file the run's summary says it wrote."""
    try:
        model, standardizer = load_model(model_path, summary["model_sha256"])
    except ValueError as refusal:
        raise SystemExit(str(refusal)) from None
    return model.decision_function, standardizer


def main(argv: Sequence[str] | None = None, data: PreparedData | None = None) -> Path:
    args = parse_args(argv, __doc__.splitlines()[0], run_dir=Path("runs") / "trees")
    return score(args, "trees", load, data=data)


if __name__ == "__main__":
    main()
