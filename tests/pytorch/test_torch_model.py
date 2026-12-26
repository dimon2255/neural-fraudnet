"""The PyTorch network: its shape, its starting weights, and weights copied from the engine.

Skipped when PyTorch is not installed.
"""

import math

import numpy as np
import pytest

from fraudnet.engine import MLP, Tensor

torch = pytest.importorskip("torch")

from fraudnet.pytorch.model import Dropout, TorchMLP, copy_engine_weights


def kinds(model):
    return [type(layer).__name__ for layer in model.layers]


# ------------------------------------------------------------------ architecture


def test_the_layers_are_linear_and_relu_pairs_then_one_output():
    model = TorchMLP(in_features=29, hidden_sizes=[32, 16])

    assert kinds(model) == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]
    shapes = [(layer.in_features, layer.out_features) for layer in model.linear_layers()]
    assert shapes == [(29, 32), (32, 16), (16, 1)]
    assert model(torch.zeros(7, 29)).shape == (7, 1)


def test_no_hidden_sizes_gives_a_single_linear_layer():
    model = TorchMLP(in_features=29, hidden_sizes=[])

    assert kinds(model) == ["Linear"]
    assert model.linear_layers()[0].weight.shape == (1, 29)  # PyTorch's layout: (outputs, inputs)


def test_it_has_as_many_weights_as_the_engine_network():
    engine = MLP(in_features=29, hidden_sizes=[32, 16], rng=np.random.default_rng(0))
    model = TorchMLP(in_features=29, hidden_sizes=[32, 16])

    ours = sum(parameter.data.size for parameter in engine.parameters())
    theirs = sum(parameter.numel() for parameter in model.parameters())
    assert theirs == ours == 29 * 32 + 32 + 32 * 16 + 16 + 16 + 1


# --------------------------------------------------------------- starting weights


def test_weights_start_with_he_initialisation_and_biases_at_zero():
    model = TorchMLP(
        in_features=200, hidden_sizes=[400], generator=torch.Generator().manual_seed(0)
    )
    first, last = model.linear_layers()

    # 80,000 weights with standard deviation sqrt(2 / 200) = 0.1. PyTorch's own
    # default for this layer would give 0.041, and biases that are not zero.
    assert first.weight.std().item() == pytest.approx(math.sqrt(2 / 200), rel=0.02)
    assert abs(first.weight.mean().item()) < 0.002
    assert last.weight.std().item() == pytest.approx(math.sqrt(2 / 400), rel=0.15)
    assert torch.count_nonzero(first.bias) == 0
    assert torch.count_nonzero(last.bias) == 0


def test_the_starting_weights_are_drawn_layer_by_layer_from_the_input_side():
    """The order of the draws is part of what a seed means: every recorded run depends on it."""
    model = TorchMLP(
        in_features=5, hidden_sizes=[4, 3], generator=torch.Generator().manual_seed(11)
    )

    # The same draws, made here in the order the layers come in.
    generator = torch.Generator().manual_seed(11)
    for layer in model.linear_layers():
        spread = math.sqrt(2.0 / layer.in_features)
        expected = torch.empty_like(layer.weight).normal_(0.0, spread, generator=generator)
        assert torch.equal(layer.weight, expected)


def starting_weight(seed):
    model = TorchMLP(in_features=5, hidden_sizes=[4], generator=torch.Generator().manual_seed(seed))
    return model.linear_layers()[0].weight.detach().clone()


def test_the_generator_decides_the_starting_weights():
    assert torch.equal(starting_weight(3), starting_weight(3))
    assert not torch.equal(starting_weight(3), starting_weight(4))


def test_the_global_seed_does_not_decide_the_starting_weights():
    torch.manual_seed(1)
    first = starting_weight(3)
    torch.manual_seed(2)

    assert torch.equal(starting_weight(3), first)


# ------------------------------------------------------- weights from the engine


def engine_network(hidden_sizes, in_features=6, seed=0):
    """An engine network whose biases are not zero, so that copying them is checked too."""
    rng = np.random.default_rng(seed)
    model = MLP(in_features=in_features, hidden_sizes=hidden_sizes, rng=rng)
    for parameter in model.parameters():
        parameter.data += rng.normal(scale=0.3, size=parameter.shape)
    return model, rng


@pytest.mark.parametrize(
    "hidden_sizes",
    [
        pytest.param([5, 3], id="layers_of_different_widths"),
        # Six inputs and two layers of six: square weights, which a missing
        # transpose would copy without complaint and with the wrong result.
        pytest.param([6, 6], id="square_layers"),
        pytest.param([], id="no_hidden_layer"),
    ],
)
def test_a_model_with_copied_weights_scores_rows_as_the_engine_does(hidden_sizes):
    engine, rng = engine_network(hidden_sizes)
    model = TorchMLP(in_features=6, hidden_sizes=hidden_sizes).double()
    x = rng.normal(size=(40, 6))

    copy_engine_weights(engine, model)

    np.testing.assert_allclose(
        model(torch.from_numpy(x)).detach().numpy(), engine(Tensor(x)).data, rtol=1e-12, atol=1e-14
    )


def test_copying_does_not_tie_the_two_models_together():
    engine, _ = engine_network([4])
    model = TorchMLP(in_features=6, hidden_sizes=[4]).double()
    copy_engine_weights(engine, model)
    copied = model.linear_layers()[0].weight.detach().clone()

    engine.parameters()[0].data += 1.0

    assert torch.equal(model.linear_layers()[0].weight, copied)


def test_copying_into_a_32_bit_model_rounds_each_weight_to_32_bits():
    engine, _ = engine_network([4])
    model = TorchMLP(in_features=6, hidden_sizes=[4])  # PyTorch's default precision

    copy_engine_weights(engine, model)

    layer = model.linear_layers()[0]
    assert layer.weight.dtype == torch.float32
    np.testing.assert_array_equal(
        layer.weight.detach().numpy(), engine.parameters()[0].data.T.astype(np.float32)
    )


def test_copying_between_different_architectures_is_refused():
    engine, _ = engine_network([5, 3])

    with pytest.raises(ValueError, match="2 linear layers"):
        copy_engine_weights(engine, TorchMLP(in_features=6, hidden_sizes=[5]))
    with pytest.raises(ValueError, match="does not fit"):
        copy_engine_weights(engine, TorchMLP(in_features=6, hidden_sizes=[5, 4]))


# ----------------------------------------------------------------------- dropout
# These check where the layer is placed. What it computes is exercise 5.


def test_without_a_dropout_rate_the_network_has_no_dropout_layer():
    assert "Dropout" not in kinds(TorchMLP(in_features=29, hidden_sizes=[32, 16]))


def test_a_dropout_rate_adds_a_layer_after_every_relu():
    model = TorchMLP(in_features=29, hidden_sizes=[32, 16], dropout=0.25)

    assert kinds(model) == ["Linear", "ReLU", "Dropout", "Linear", "ReLU", "Dropout", "Linear"]
    assert all(layer.p == 0.25 for layer in model.layers if isinstance(layer, Dropout))


@pytest.mark.parametrize("rate", [-0.1, 1.0, 1.5])
def test_an_impossible_dropout_rate_is_refused(rate):
    with pytest.raises(ValueError, match="dropout rate"):
        TorchMLP(in_features=4, hidden_sizes=[3], dropout=rate)
    with pytest.raises(ValueError, match="dropout rate"):
        Dropout(rate)
