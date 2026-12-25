"""Optimisers: rules that turn gradients into parameter updates."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .tensor import Tensor

__all__ = ["SGD", "Adam"]


class Optimizer:
    def __init__(self, params: Iterable[Tensor]) -> None:
        self.params = list(params)

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent: step against the gradient.

    param = param - lr * grad
    """

    def __init__(self, params: Iterable[Tensor], lr: float = 0.01, momentum: float = 0.0) -> None:
        super().__init__(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):  # noqa: B007 (`i` is for exercise 2)
            if p.grad is None:
                continue
            if self.momentum != 0.0:
                # EXERCISE 2. Momentum keeps a running direction per parameter,
                # so steps build up speed along a consistent slope and noisy
                # gradients partly cancel:
                #     velocity = momentum * velocity + grad
                #     param    = param - lr * velocity
                # `self.velocity[i]` is the velocity for `self.params[i]`.
                # The test in tests/engine/test_exercises.py tells you when it is right.

                velocity = self.momentum * self.velocity[i] + p.grad
                param = p.data - self.lr * velocity

                self.velocity[i] = velocity
                p.data = param

                continue
            p.data -= self.lr * p.grad


class Adam(Optimizer):
    """Adam: a separate, self-adjusting step size for every parameter.

    It tracks two running averages per parameter:
      m, the average gradient (which way to go, as momentum does), and
      v, the average squared gradient (how large gradients have been).
    The step is m / sqrt(v): a parameter with consistently large gradients
    takes small steps and one with small gradients takes large steps.

    Both averages start at zero, which biases them towards zero in the first
    steps. Dividing by (1 - beta^t) removes that bias.

    `weight_decay` adds an L2 penalty by adding weight_decay * param to the
    gradient, the same convention as `torch.optim.Adam`.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        # One step count per parameter, as in PyTorch: the bias correction must
        # use the number of updates this parameter has had, and a parameter
        # with no gradient on some step has had none on that step.
        self.steps = [0 for _ in self.params]
        self.m = [np.zeros_like(p.data) for p in self.params]
        self.v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.steps[i] += 1
            t = self.steps[i]
            grad = p.grad
            if self.weight_decay != 0.0:
                grad = grad + self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * grad
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * grad * grad
            m_hat = self.m[i] / (1.0 - self.beta1**t)
            v_hat = self.v[i] / (1.0 - self.beta2**t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
