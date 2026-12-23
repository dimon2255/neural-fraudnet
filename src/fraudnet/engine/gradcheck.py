"""Numerical gradient checking: the test that keeps backpropagation honest.

The definition of a derivative needs no calculus rules at all:

    df/dx  ~=  (f(x + eps) - f(x - eps)) / (2 * eps)

It is far too slow to train with (two forward passes per number in the model)
but it is an independent answer to compare the fast analytic gradients against.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .tensor import Tensor

__all__ = ["numerical_gradient", "check_gradients"]


def numerical_gradient(f: Callable[[], Tensor], x: Tensor, eps: float = 1e-6) -> np.ndarray:
    """Gradient of the single-number output of `f()` with respect to `x`, by nudging `x`."""
    grad = np.zeros_like(x.data)
    for index in np.ndindex(x.data.shape):
        original = x.data[index]
        x.data[index] = original + eps
        plus = f().data.item()
        x.data[index] = original - eps
        minus = f().data.item()
        x.data[index] = original
        grad[index] = (plus - minus) / (2.0 * eps)
    return grad


def check_gradients(
    f: Callable[[], Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> None:
    """Assert that backpropagation through `f` agrees with numerical gradients."""
    for x in inputs:
        x.grad = None
    f().backward()
    for i, x in enumerate(inputs):
        analytic = x.grad if x.grad is not None else np.zeros_like(x.data)
        numeric = numerical_gradient(f, x, eps)
        np.testing.assert_allclose(
            analytic, numeric, rtol=rtol, atol=atol, err_msg=f"gradient of input {i} is wrong"
        )
