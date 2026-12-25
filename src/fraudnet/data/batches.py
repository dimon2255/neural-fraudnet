"""Mini-batches: training on a few rows at a time."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

__all__ = ["iterate_minibatches"]


def iterate_minibatches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield `(x_batch, y_batch)` pairs that together cover every row once.

    One full pass over the data is an epoch. Updating the weights after each
    batch instead of once per epoch gives hundreds of updates for the cost of
    one pass, and the noise from seeing only part of the data helps the
    optimiser move out of poor regions.

    With `rng`, the rows are put in a fresh random order on every call, so no
    two epochs see the same batches. Without it the rows keep their order,
    which is what evaluation wants.

    The last batch is smaller when `batch_size` does not divide the row count.

    Batch size matters more than usual when positives are rare. At a fraud
    rate of 0.2%, a batch of 256 rows holds a fraud only about four times in
    ten, so most updates would be computed from genuine rows alone.
    """
    if len(x) != len(y):
        raise ValueError(f"{len(x)} rows of features but {len(y)} rows of labels")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    rows = len(x)
    if rng is None:
        for start in range(0, rows, batch_size):
            yield x[start : start + batch_size], y[start : start + batch_size]
        return

    order = rng.permutation(rows)
    for start in range(0, rows, batch_size):
        chosen = order[start : start + batch_size]
        yield x[chosen], y[chosen]
