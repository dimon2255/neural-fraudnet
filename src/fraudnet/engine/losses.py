"""Loss functions."""

from __future__ import annotations

import numpy as np

from .tensor import Tensor, stable_sigmoid

__all__ = ["bce_with_logits"]


def bce_with_logits(logits: Tensor, targets, pos_weight: float = 1.0) -> Tensor:
    """Mean binary cross-entropy, computed straight from logits.

    With p = sigmoid(z) the loss for one example is

        -[ pos_weight * y * log(p) + (1 - y) * log(1 - p) ]

    `pos_weight` > 1 makes a missed positive (a missed fraud) cost more than a
    false alarm, which is how the loss is told about class imbalance.

    Computing sigmoid first and log second breaks for large |z|: sigmoid rounds
    to exactly 0 or 1 and log returns -inf. Algebra removes the problem. Using
    softplus(-z) = log(1 + exp(-z)):

        log(p)     = -softplus(-z)
        log(1 - p) = -z - softplus(-z)
        loss       = (1 - y) * z + (1 + (pos_weight - 1) * y) * softplus(-z)

    and softplus(-z) = max(-z, 0) + log(1 + exp(-|z|)) never overflows.

    The gradient is as simple as the forward pass is fiddly:

        dloss/dz = (1 - y) * p - pos_weight * y * (1 - p)      (= p - y when pos_weight is 1)

    which is why this is one operation with its own backward function instead
    of a chain of sigmoid and log operations.
    """
    y = targets.data if isinstance(targets, Tensor) else np.asarray(targets, dtype=np.float64)
    z = logits.data
    if y.shape != z.shape:
        # (N,) against (N, 1) would silently broadcast to (N, N) and train on nonsense.
        raise ValueError(f"logits have shape {z.shape} but targets have shape {y.shape}")

    softplus_neg_z = np.maximum(-z, 0.0) + np.log1p(np.exp(-np.abs(z)))
    per_example = (1.0 - y) * z + (1.0 + (pos_weight - 1.0) * y) * softplus_neg_z

    def backward(grad: np.ndarray) -> None:
        p = stable_sigmoid(z)
        dz = ((1.0 - y) * p - pos_weight * y * (1.0 - p)) / z.size  # / size: the mean
        logits._accumulate(grad * dz)

    return Tensor._result(per_example.mean(), (logits,), "bce_with_logits", backward)
