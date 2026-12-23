"""Layers: initialisation, wiring and parameter bookkeeping."""

import numpy as np

from fraudnet.engine import MLP, SGD, Linear, ReLU, Sequential, Tensor


def test_linear_uses_he_initialisation_on_the_input_width():
    layer = Linear(400, 100, np.random.default_rng(0))

    assert layer.weight.shape == (400, 100)
    # sqrt(2 / 400) = 0.0707. Scaling by the output width instead would give 0.1414.
    np.testing.assert_allclose(layer.weight.data.std(), np.sqrt(2.0 / 400), rtol=0.05)
    np.testing.assert_allclose(layer.weight.data.mean(), 0.0, atol=0.002)
    np.testing.assert_array_equal(layer.bias.data, np.zeros(100))


def test_linear_forward_is_x_times_weight_plus_bias():
    rng = np.random.default_rng(1)
    layer = Linear(4, 3, rng)
    layer.bias.data += rng.normal(size=3)
    x = rng.normal(size=(5, 4))

    np.testing.assert_allclose(layer(Tensor(x)).data, x @ layer.weight.data + layer.bias.data)


def test_mlp_builds_the_requested_layers():
    model = MLP(in_features=6, hidden_sizes=[8, 4], rng=np.random.default_rng(2), out_features=3)

    kinds = [type(layer).__name__ for layer in model.layers]
    assert kinds == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]
    assert [p.shape for p in model.parameters()] == [(6, 8), (8,), (8, 4), (4,), (4, 3), (3,)]
    assert model(Tensor(np.zeros((5, 6)))).shape == (5, 3)


def test_mlp_output_is_a_single_logit_per_row_by_default():
    model = MLP(in_features=6, hidden_sizes=[8], rng=np.random.default_rng(3))

    assert model(Tensor(np.zeros((5, 6)))).shape == (5, 1)


def test_zero_grad_clears_every_parameter():
    model = MLP(in_features=3, hidden_sizes=[4], rng=np.random.default_rng(4))
    model(Tensor(np.ones((2, 3)))).sum().backward()
    assert all(p.grad is not None for p in model.parameters())

    model.zero_grad()

    assert all(p.grad is None for p in model.parameters())


def test_a_layer_used_twice_is_listed_and_updated_once():
    rng = np.random.default_rng(5)
    shared = Linear(3, 3, rng)
    shared.bias.data += rng.normal(size=3)
    model = Sequential(shared, ReLU(), shared)
    assert len(model.parameters()) == 2

    model(Tensor(rng.normal(size=(4, 3)))).sum().backward()
    expected = [p.data - 0.1 * p.grad for p in (shared.weight, shared.bias)]
    SGD(model.parameters(), lr=0.1).step()

    np.testing.assert_allclose(shared.weight.data, expected[0])
    np.testing.assert_allclose(shared.bias.data, expected[1])
