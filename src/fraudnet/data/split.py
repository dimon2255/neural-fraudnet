"""Splitting by time: train on the past, measure on the future."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["TimeSplit", "split_by_time"]


@dataclass(frozen=True)
class TimeSplit:
    """Row numbers of the three parts, each in the original row order."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def split_by_time(seconds: np.ndarray, validation_from: float, test_from: float) -> TimeSplit:
    """Cut the rows into three parts at two points in time.

        time < validation_from                  train
        validation_from <= time < test_from     validation
        test_from <= time                       test

    A fraud model in use always scores transactions made after the ones it
    learnt from. A random split hides that: it puts transactions from the same
    minute, and from the same run of fraud on one stolen card, on both sides,
    so the model is tested on a past it has partly seen and looks better than
    it is. Cutting at points in time keeps every training row strictly before
    every validation row, and every validation row before every test row.

    The cut uses the time values, not the row positions, so two transactions
    in the same second always land in the same part and the result does not
    depend on how the rows are ordered.
    """
    seconds = np.asarray(seconds)
    if not validation_from < test_from:
        raise ValueError(
            f"validation must start before test: got {validation_from} and {test_from}"
        )

    split = TimeSplit(
        train=np.flatnonzero(seconds < validation_from),
        validation=np.flatnonzero((seconds >= validation_from) & (seconds < test_from)),
        test=np.flatnonzero(seconds >= test_from),
    )
    for name in ("train", "validation", "test"):
        if len(getattr(split, name)) == 0:
            raise ValueError(f"the {name} part is empty: no row falls in its time range")
    return split
