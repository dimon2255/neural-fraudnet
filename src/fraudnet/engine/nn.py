"""Layers: the building blocks of a network."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .tensor import Tensor

__all__ = ["Module", "Linear", "ReLU", "Sequential", "MLP"]


class Module:
    """Something that maps a tensor to a tensor and may own trainable parameters."""

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)

    def parameters(self) -> list[Tensor]:
        return []

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.grad = None


class Linear(Module):
    """y = x @ W + b, with W of shape (in_features, out_features)."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator) -> None:
        # He initialisation: standard deviation sqrt(2 / fan_in). ReLU zeroes
        # about half of its inputs, and the factor 2 compensates, so the size
        # of the signal stays roughly constant from layer to layer instead of
        # shrinking to nothing or blowing up.
        std = np.sqrt(2.0 / in_features)
        self.weight = Tensor(
            rng.normal(0.0, std, size=(in_features, out_features)), requires_grad=True
        )
        self.bias = Tensor(np.zeros(out_features), requires_grad=True)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias

    def parameters(self) -> list[Tensor]:
        return [self.weight, self.bias]


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Sequential(Module):
    """Apply layers one after another."""

    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self) -> list[Tensor]:
        # A layer may appear more than once (shared weights). Each parameter is
        # listed once, or an optimiser would update it once per appearance.
        unique = {id(p): p for layer in self.layers for p in layer.parameters()}
        return list(unique.values())


class MLP(Sequential):
    """Multi-layer perceptron: Linear and ReLU pairs, then a final Linear.

    The output is a raw score (a logit), not a probability. The loss works on
    logits for numerical stability; apply a sigmoid to get a probability.
    """

    def __init__(
        self,
        in_features: int,
        hidden_sizes: Sequence[int],
        rng: np.random.Generator,
        out_features: int = 1,
    ) -> None:
        layers: list[Module] = []
        width = in_features
        for hidden in hidden_sizes:
            layers += [Linear(width, hidden, rng), ReLU()]
            width = hidden
        layers.append(Linear(width, out_features, rng))
        super().__init__(*layers)
