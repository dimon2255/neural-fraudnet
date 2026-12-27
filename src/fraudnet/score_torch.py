"""Score one part of the data with a network trained by `train_torch`.

    python -m fraudnet.score_torch                           # the validation part of runs/torch
    python -m fraudnet.score_torch --run-dir runs/other      # another run

This is `score_engine` for the PyTorch network: it writes the same
`scores-validation.npz`, which `fraudnet.evaluate` turns into measurements.
`--part test` scores the test part instead, and is refused until the
validation part has been evaluated.

The model is scored on the processor, in the precision it was trained in,
whatever device it was trained on. What the scoring scripts share is in
`scoring.py`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .data.pipeline import PreparedData
from .data.preprocess import Standardizer
from .pytorch.saving import load_model
from .pytorch.training import predict_logits
from .scoring import Predict, parse_args, score

__all__ = ["load", "main"]


def load(model_path: Path, summary: dict) -> tuple[Predict, Standardizer]:
    """Open the run's model file, which holds the architecture as well as the weights."""
    model, standardizer = load_model(model_path)
    dtype = next(model.parameters()).dtype

    def predict(x: np.ndarray) -> np.ndarray:
        return predict_logits(model, torch.from_numpy(x).to(dtype)).numpy()

    return predict, standardizer


def main(argv: Sequence[str] | None = None, data: PreparedData | None = None) -> Path:
    args = parse_args(argv, __doc__.splitlines()[0], run_dir=Path("runs") / "torch")
    return score(args, "pytorch", load, data=data)


if __name__ == "__main__":
    main()
