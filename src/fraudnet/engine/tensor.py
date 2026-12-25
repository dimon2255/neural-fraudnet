"""Reverse-mode automatic differentiation on NumPy arrays.

A `Tensor` wraps a NumPy array. Every operation on tensors returns a new tensor
that remembers which tensors it was computed from (its parents) and how to hand
a gradient back to them (its backward function). `Tensor.backward()` walks that
record from the output to the inputs and applies the chain rule once per
operation. That walk is backpropagation.

Convention used throughout: for a tensor `t`, `t.grad` holds dL/dt, the
derivative of the final scalar L with respect to every element of `t`, so
`t.grad` always has the same shape as `t.data`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["Tensor"]

BackwardFn = Callable[[np.ndarray], None]


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reduce `grad` to `shape` by summing over the axes NumPy broadcast.

    If a bias of shape (4,) was broadcast to (3, 4) in the forward pass, each
    bias element was used 3 times, so its gradient is the sum of the 3
    gradients that flow back to it.
    """
    extra = grad.ndim - len(shape)
    if extra > 0:  # axes that broadcasting added on the left
        grad = grad.sum(axis=tuple(range(extra)))
    stretched = tuple(i for i, size in enumerate(shape) if size == 1 and grad.shape[i] != 1)
    if stretched:  # axes that broadcasting stretched from size 1
        grad = grad.sum(axis=stretched, keepdims=True)
    return grad


def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)) without overflow: exp is only ever called on a value <= 0."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def _wrap(value) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)


class Tensor:
    """A NumPy array that can take part in automatic differentiation."""

    __slots__ = ("data", "grad", "requires_grad", "_parents", "_backward", "_op")

    # Makes `ndarray + Tensor` call `Tensor.__radd__` instead of NumPy looping over us.
    __array_ufunc__ = None

    def __init__(self, data, requires_grad: bool = False) -> None:
        if isinstance(data, Tensor):
            data = data.data
        self.data: np.ndarray = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: np.ndarray | None = None
        self._parents: tuple[Tensor, ...] = ()
        self._backward: BackwardFn | None = None
        self._op = ""

    # ------------------------------------------------------------------ basics

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def item(self) -> float:
        return self.data.item()

    def __repr__(self) -> str:
        grad = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({self.data}{grad})"

    @staticmethod
    def _result(data, parents: tuple[Tensor, ...], op: str, backward: BackwardFn) -> Tensor:
        """Build the output of an operation and record how it was made."""
        out = Tensor(data)
        out._op = op
        if any(p.requires_grad for p in parents):
            out.requires_grad = True
            out._parents = parents
            out._backward = backward
        return out

    def _accumulate(self, grad: np.ndarray) -> None:
        """Add one incoming gradient to `.grad`.

        A tensor used in several places receives one gradient per use, and the
        chain rule says the total derivative is their sum.
        """
        if np.shape(grad) != self.data.shape:
            raise RuntimeError(
                f"gradient of shape {np.shape(grad)} does not fit tensor of shape "
                f"{self.data.shape} (produced by: {self._op or 'leaf'})"
            )
        if self.grad is None:
            self.grad = np.array(grad, dtype=np.float64)  # our own copy
        else:
            self.grad = self.grad + grad

    # -------------------------------------------------------------- arithmetic

    def __add__(self, other) -> Tensor:
        other = _wrap(other)

        def backward(grad: np.ndarray) -> None:
            # d(a + b)/da = 1 and d(a + b)/db = 1: the gradient passes through.
            if self.requires_grad:
                self._accumulate(_unbroadcast(grad, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(grad, other.shape))

        return Tensor._result(self.data + other.data, (self, other), "add", backward)

    def __mul__(self, other) -> Tensor:
        other = _wrap(other)

        def backward(grad: np.ndarray) -> None:
            # d(a * b)/da = b and d(a * b)/db = a
            if self.requires_grad:
                self._accumulate(_unbroadcast(grad * other.data, self.shape))
            if other.requires_grad:
                other._accumulate(_unbroadcast(grad * self.data, other.shape))

        return Tensor._result(self.data * other.data, (self, other), "mul", backward)

    def __pow__(self, exponent: float) -> Tensor:
        if not isinstance(exponent, (int, float)):
            raise TypeError("the exponent must be a plain int or float")

        def backward(grad: np.ndarray) -> None:
            # d(x^n)/dx = n * x^(n - 1). x^0 is the constant 1, so its gradient
            # is 0; the formula alone would compute 0 * (1 / 0) = nan at x = 0.
            if exponent == 0:
                self._accumulate(np.zeros_like(self.data))
            else:
                self._accumulate(grad * exponent * self.data ** (exponent - 1))

        return Tensor._result(self.data**exponent, (self,), "pow", backward)

    def __matmul__(self, other) -> Tensor:
        other = _wrap(other)
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("matmul supports 2-D tensors only")

        def backward(grad: np.ndarray) -> None:
            # For C = A @ B:  dL/dA = dL/dC @ B^T  and  dL/dB = A^T @ dL/dC
            if self.requires_grad:
                self._accumulate(grad @ other.data.T)
            if other.requires_grad:
                other._accumulate(self.data.T @ grad)

        return Tensor._result(self.data @ other.data, (self, other), "matmul", backward)

    # The remaining arithmetic is built from the four operations above, so it
    # needs no gradient code of its own.

    def __neg__(self) -> Tensor:
        return self * -1.0

    def __sub__(self, other) -> Tensor:
        return self + (-_wrap(other))

    def __truediv__(self, other) -> Tensor:
        return self * _wrap(other) ** -1.0

    def __radd__(self, other) -> Tensor:
        return self + other

    def __rmul__(self, other) -> Tensor:
        return self * other

    def __rsub__(self, other) -> Tensor:
        return (-self) + other

    def __rtruediv__(self, other) -> Tensor:
        return _wrap(other) * self**-1.0

    def __rmatmul__(self, other) -> Tensor:
        return _wrap(other) @ self

    # -------------------------------------------------------------- reductions

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        def backward(grad: np.ndarray) -> None:
            # Every summed element contributed with weight 1, so each one
            # receives the gradient of the sum it went into.
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis)  # put the summed axes back
            self._accumulate(np.broadcast_to(grad, self.shape))

        return Tensor._result(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum", backward)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        total = self.sum(axis=axis, keepdims=keepdims)
        count = self.data.size // total.data.size
        return total * (1.0 / count)

    # ------------------------------------------------------ elementwise functions

    def relu(self) -> Tensor:
        def backward(grad: np.ndarray) -> None:
            # Slope 1 where the input was positive, 0 elsewhere.
            self._accumulate(grad * (self.data > 0))

        return Tensor._result(np.maximum(self.data, 0.0), (self,), "relu", backward)

    def sigmoid(self) -> Tensor:
        value = stable_sigmoid(self.data)

        def backward(grad: np.ndarray) -> None:
            # d(sigmoid)/dx = sigmoid * (1 - sigmoid)
            self._accumulate(grad * value * (1.0 - value))

        return Tensor._result(value, (self,), "sigmoid", backward)

    def exp(self) -> Tensor:
        value = np.exp(self.data)

        def backward(grad: np.ndarray) -> None:
            # d(e^x)/dx = e^x
            self._accumulate(grad * value)

        return Tensor._result(value, (self,), "exp", backward)

    def log(self) -> Tensor:
        def backward(grad: np.ndarray) -> None:
            # d(ln x)/dx = 1 / x
            self._accumulate(grad / self.data)

        return Tensor._result(np.log(self.data), (self,), "log", backward)

    def tanh(self) -> Tensor:
        """Hyperbolic tangent.

        EXERCISE 1. Follow the pattern of `sigmoid` above:
          1. compute the forward value with `np.tanh`,
          2. write `backward`, using d(tanh x)/dx = 1 - tanh(x)^2,
          3. return `Tensor._result(...)`.
        The tests in tests/engine/test_exercises.py tell you when it is right.
        """
        value = np.tanh(self.data)

        def backward(grad: np.ndarray) -> None:

            # d(sigmoid)/dx = sigmoid * (1 - sigmoid)

            #  using d(tanh x)/dx = 1 - tanh(x)^2
            self._accumulate(grad * (1 - value**2))

        return Tensor._result(value, (self,), "tanh", backward)

    # ---------------------------------------------------------- backpropagation

    def backward(self, grad: np.ndarray | None = None) -> None:
        """Compute dL/dt for every tensor `t` this one was computed from.

        Called with no argument on a single-number output L, it starts from
        dL/dL = 1. Gradients add up in the `.grad` of the leaf tensors (the
        ones you created yourself), so clear them between training steps.
        """
        if not self.requires_grad:
            raise RuntimeError("nothing this tensor was computed from requires a gradient")
        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("backward() needs `grad` unless the output is a single number")
            grad = np.ones_like(self.data)

        order = self._topological_order()
        for node in order:
            if node._parents:  # intermediate results start every pass clean;
                node.grad = None  # leaves keep accumulating, as in PyTorch
        self._accumulate(np.asarray(grad, dtype=np.float64))

        # Reverse order guarantees a node has received the gradients from all
        # of its uses before it passes its own gradient on to its parents.
        for node in reversed(order):
            if node._backward is not None:
                node._backward(node.grad)

    def _topological_order(self) -> list[Tensor]:
        """Every tensor that needs a gradient, each one after all of its parents.

        Depth-first search written with an explicit stack, so a very deep graph
        cannot hit Python's recursion limit.
        """
        order: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, parents_done = stack.pop()
            if parents_done:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for parent in node._parents:
                if parent.requires_grad and id(parent) not in visited:
                    stack.append((parent, False))
        return order
