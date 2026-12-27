"""The network of milestone 1, written with PyTorch's building blocks.

Three things live here:

- `TorchMLP` is the same architecture as `fraudnet.engine.MLP`.
- `copy_engine_weights` makes a PyTorch model start from an engine model's
  weights, which is what lets the two be compared number for number.
- `Dropout` is a layer the engine does not have. Its forward pass is exercise 5.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from ..engine import Module as EngineModule

__all__ = ["Dropout", "TorchMLP", "copy_engine_weights"]


def _check_rate(p: float) -> None:
    if not 0.0 <= p < 1.0:
        raise ValueError(f"the dropout rate must be at least 0 and below 1, got {p}")


class Dropout(nn.Module):
    """Replace a random share `p` of the values passing through by zero, in training only.

    Each value is kept with probability 1 - p and zeroed otherwise, and the
    choice is made afresh on every call. The network then cannot lean on any
    single hidden unit, because that unit is missing from a share of the
    training steps. It limits overfitting in a different way from weight
    decay, which keeps the weights small.

    Zeroing values makes the layer's output smaller on average than it would
    be with nothing dropped, and nothing is dropped in evaluation. To keep the
    two averages equal, the values that survive are divided by 1 - p. This is
    called inverted dropout, and it is why evaluation needs no adjustment.

    Every `nn.Module` has a `training` attribute: True after `model.train()`
    and False after `model.eval()`. That is how a layer knows which of the two
    it is doing. Forgetting to switch is a classic mistake: a model scored in
    training mode gives a different answer on every call.

    PyTorch ships this layer as `nn.Dropout`. It is written out here once so
    that the switch between the two modes is not a mystery.

    EXERCISE 5. Write `forward`. When the layer is not training, return `x`
    as it is. When it is, build a mask with the shape of `x` that is 1 where a
    value is kept and 0 where it is dropped, multiply `x` by it, and divide by
    `1 - self.p`. `torch.rand_like(x)` gives a uniform random number between
    0 and 1 for every value of `x`, and comparing it with `self.p` gives True
    or False per value.
    The tests in tests/pytorch/test_exercises_5_and_6.py tell you when it is right.
    """

    def __init__(self, p: float) -> None:
        super().__init__()
        _check_rate(p)
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        if self.p == 0:
            return x

        x_rand = torch.rand_like(x)
        mask = x_rand > self.p

        return mask * x / (1 - self.p)


class TorchMLP(nn.Module):
    """Multi-layer perceptron: Linear and ReLU pairs, then a final Linear.

    The same architecture as `fraudnet.engine.MLP`, and the same starting
    scheme: He initialisation for the weights and zero for the biases.
    PyTorch's own default for `nn.Linear` is a different scheme, so the
    weights are set here, from `generator`. The same seed gives the same
    starting weights.

    The output is a raw score (a logit), not a probability.

    A `dropout` rate above zero adds a `Dropout` layer after every ReLU.
    """

    def __init__(
        self,
        in_features: int,
        hidden_sizes: Sequence[int],
        dropout: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        _check_rate(dropout)
        # Kept so that a saved model can be rebuilt without being told its shape.
        self.in_features = in_features
        self.hidden_sizes = list(hidden_sizes)
        self.dropout = dropout

        layers: list[nn.Module] = []
        width = in_features
        for hidden in self.hidden_sizes:
            layers += [nn.Linear(width, hidden), nn.ReLU()]
            if dropout > 0.0:
                layers.append(Dropout(dropout))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.layers = nn.Sequential(*layers)

        # Setting weights is not something to differentiate through.
        with torch.no_grad():
            for layer in self.linear_layers():
                # He initialisation, as in the engine: standard deviation sqrt(2 / fan_in).
                std = math.sqrt(2.0 / layer.in_features)
                layer.weight.normal_(0.0, std, generator=generator)
                layer.bias.zero_()

    def linear_layers(self) -> list[nn.Linear]:
        """The layers that hold weights, from input to output."""
        return [layer for layer in self.layers if isinstance(layer, nn.Linear)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def copy_engine_weights(engine_model: EngineModule, model: TorchMLP) -> None:
    """Make `model` start from the weights of an engine model of the same architecture.

    The engine stores a linear layer's weight as (inputs, outputs) and PyTorch
    stores it as (outputs, inputs), so every weight is transposed on the way.
    The values are copied, not shared: training one model afterwards does not
    move the other.
    """
    parameters = engine_model.parameters()
    layers = model.linear_layers()
    if len(parameters) != 2 * len(layers):
        raise ValueError(
            f"the engine model has {len(parameters)} parameter arrays, "
            f"but a PyTorch model with {len(layers)} linear layers needs {2 * len(layers)}"
        )
    with torch.no_grad():
        for layer, weight, bias in zip(layers, parameters[0::2], parameters[1::2], strict=True):
            transposed = weight.data.T
            if transposed.shape != tuple(layer.weight.shape) or bias.shape != layer.bias.shape:
                raise ValueError(
                    f"an engine layer of shape {weight.shape} does not fit "
                    f"a PyTorch layer of shape {tuple(layer.weight.shape)}"
                )
            layer.weight.copy_(torch.from_numpy(transposed.copy()))
            layer.bias.copy_(torch.from_numpy(bias.data.copy()))
