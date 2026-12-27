"""The file a scoring script writes: one part of the data, as one model scored it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["PARTS", "Scores", "load_scores", "save_scores"]

PARTS = ("validation", "test")


@dataclass(frozen=True)
class Scores:
    """One model's scores on one part of the data, with what is needed to judge them.

    A score is a logit: the network's raw output, before it is turned into a
    probability. The labels and amounts travel with the scores, row for row,
    so that the evaluation needs neither the dataset nor the model.

    `model_sha256` is the SHA-256 of the model file the scores came from. It
    is how a later step can tell whether these are still the scores of the
    model in the run folder, or of one that has since been replaced.
    """

    part: str  # "validation" or "test"
    logits: np.ndarray  # (rows,)
    labels: np.ndarray  # (rows,) 1.0 for fraud
    amounts: np.ndarray  # (rows,) transaction amounts, unscaled
    model_sha256: str

    def __post_init__(self) -> None:
        if self.part not in PARTS:
            raise ValueError(f"part must be one of {PARTS}, got {self.part!r}")
        for name in ("logits", "labels", "amounts"):
            array = np.asarray(getattr(self, name), dtype=np.float64)
            if array.ndim != 1:
                raise ValueError(f"{name} must have one value per row, got shape {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains values that are not finite numbers")
            object.__setattr__(self, name, array)
        if not len(self.logits) == len(self.labels) == len(self.amounts):
            raise ValueError("logits, labels and amounts must have the same number of rows")
        if not np.isin(self.labels, (0.0, 1.0)).all():
            raise ValueError("labels must be 0 or 1")
        if (self.amounts < 0).any():
            raise ValueError("amounts cannot be negative")

    @property
    def rows(self) -> int:
        return len(self.logits)

    @property
    def frauds(self) -> int:
        return int(self.labels.sum())

    def same_rows_as(self, other: Scores) -> bool:
        """Whether two models were scored on the same rows, as far as the file can tell."""
        return (
            self.part == other.part
            and np.array_equal(self.labels, other.labels)
            and np.array_equal(self.amounts, other.amounts)
        )


def save_scores(path: Path, scores: Scores) -> None:
    """Write the scores to an .npz file.

    The file is written under a second name and then renamed, so a crash
    never leaves half a file at `path`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with partial.open("wb") as file:
        np.savez(
            file,
            part=np.array(scores.part),
            logits=scores.logits,
            labels=scores.labels,
            amounts=scores.amounts,
            model_sha256=np.array(scores.model_sha256),
        )
    partial.replace(path)


def load_scores(path: Path) -> Scores:
    """Read a file written by `save_scores`.

    The file holds numbers and two short strings. NumPy reads it without
    running anything found in it, which is its default (`allow_pickle=False`).
    """
    with np.load(path, allow_pickle=False) as saved:
        return Scores(
            part=str(saved["part"]),
            logits=saved["logits"],
            labels=saved["labels"],
            amounts=saved["amounts"],
            model_sha256=str(saved["model_sha256"]),
        )
