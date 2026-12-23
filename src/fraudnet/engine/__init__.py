"""A small neural-network engine written in NumPy only.

It exists to show how training works underneath a framework: automatic
differentiation, layers, a loss and optimisers. The test suite checks the
gradients against numerical gradients, and the loss, the gradients and the
optimiser steps against PyTorch.
"""

from .gradcheck import check_gradients, numerical_gradient
from .losses import bce_with_logits
from .nn import MLP, Linear, Module, ReLU, Sequential
from .optim import SGD, Adam
from .tensor import Tensor

__all__ = [
    "MLP",
    "SGD",
    "Adam",
    "Linear",
    "Module",
    "ReLU",
    "Sequential",
    "Tensor",
    "bce_with_logits",
    "check_gradients",
    "numerical_gradient",
]
