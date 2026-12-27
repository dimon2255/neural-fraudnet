"""Score one part of the data with a network trained by `train_engine`.

    python -m fraudnet.score_engine                          # the validation part of runs/engine
    python -m fraudnet.score_engine --run-dir runs/linear    # another run

Writes `scores-validation.npz` to the run folder: the model's score for
every validation row, with the row's label and amount. `fraudnet.evaluate`
turns that file into measurements. `--part test` scores the test part
instead, and is refused until the validation part has been evaluated.

What the scoring scripts share is in `scoring.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .data.pipeline import PreparedData
from .data.preprocess import Standardizer
from .engine import MLP
from .scoring import Predict, parse_args, score
from .train_engine import load_model
from .training import predict_logits

__all__ = ["load", "main"]


def load(model_path: Path, summary: dict) -> tuple[Predict, Standardizer]:
    """Rebuild the run's network from its summary and fill it with the saved weights."""
    model = MLP(
        in_features=len(summary["features"]),
        hidden_sizes=summary["settings"]["hidden"],
        # The generator only draws starting weights, and the saved ones replace them.
        rng=np.random.default_rng(0),
    )
    standardizer = load_model(model_path, model)
    return (lambda x: predict_logits(model, x)), standardizer


def main(argv: Sequence[str] | None = None, data: PreparedData | None = None) -> Path:
    args = parse_args(argv, __doc__.splitlines()[0], run_dir=Path("runs") / "engine")
    return score(args, "engine", load, data=data)


if __name__ == "__main__":
    main()
