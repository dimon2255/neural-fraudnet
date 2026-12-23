"""The pieces working together: a network actually learns."""

import numpy as np

from fraudnet.engine import MLP, Adam, Linear, Tensor, bce_with_logits


def circle_problem(rng):
    """Points inside a circle are class 1. No straight line separates the classes."""
    x = rng.uniform(-1.0, 1.0, size=(400, 2))
    y = ((x**2).sum(axis=1, keepdims=True) < 0.4).astype(np.float64)
    return x, y


def train(model, x, y, steps=300, lr=0.02):
    optimizer = Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = bce_with_logits(model(Tensor(x)), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    accuracy = ((model(Tensor(x)).data > 0.0) == (y > 0.5)).mean()
    return losses, accuracy


def test_mlp_learns_a_boundary_that_is_not_a_straight_line():
    rng = np.random.default_rng(42)
    x, y = circle_problem(rng)

    losses, accuracy = train(MLP(in_features=2, hidden_sizes=[16, 16], rng=rng), x, y)

    assert losses[-1] < 0.25 * losses[0]
    assert accuracy > 0.95


def test_a_single_linear_layer_cannot_learn_it():
    """The control: without a hidden layer the same training gets nowhere near."""
    rng = np.random.default_rng(42)
    x, y = circle_problem(rng)

    _, accuracy = train(Linear(2, 1, rng), x, y)

    assert accuracy < 0.80
