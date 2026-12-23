"""The engine against PyTorch: same numbers in, same numbers out.

Skipped when PyTorch is not installed.
"""

import numpy as np
import pytest

from fraudnet.engine import MLP, SGD, Adam, Tensor, bce_with_logits

torch = pytest.importorskip("torch")
F = torch.nn.functional


def as_torch(array, requires_grad=False):
    return torch.tensor(np.asarray(array), dtype=torch.float64, requires_grad=requires_grad)


# ------------------------------------------------------------ forward and backward


def test_mlp_loss_and_every_gradient_match_pytorch():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 10))
    y = (rng.random((32, 1)) < 0.2).astype(np.float64)

    model = MLP(in_features=10, hidden_sizes=[16, 8], rng=rng)
    for p in model.parameters():  # non-zero biases, so their gradients are exercised too
        p.data += rng.normal(scale=0.1, size=p.shape)
    loss = bce_with_logits(model(Tensor(x)), y, pos_weight=4.0)
    loss.backward()

    # The same network written with PyTorch operations, starting from the same weights.
    params = [as_torch(p.data, requires_grad=True) for p in model.parameters()]
    layers = list(zip(params[0::2], params[1::2], strict=True))
    h = as_torch(x)
    for i, (weight, bias) in enumerate(layers):
        h = h @ weight + bias
        if i < len(layers) - 1:
            h = torch.relu(h)
    torch_loss = F.binary_cross_entropy_with_logits(h, as_torch(y), pos_weight=as_torch(4.0))
    torch_loss.backward()

    np.testing.assert_allclose(loss.data, torch_loss.item(), rtol=1e-12)
    for ours, theirs in zip(model.parameters(), params, strict=True):
        np.testing.assert_allclose(ours.grad, theirs.grad.numpy(), rtol=1e-9, atol=1e-14)


def assert_expression_matches_pytorch(expression, arrays):
    """Run one expression on engine tensors and on PyTorch tensors; compare value and gradients."""
    ours = [Tensor(a, requires_grad=True) for a in arrays]
    theirs = [as_torch(a, requires_grad=True) for a in arrays]
    out = expression(*ours)
    torch_out = expression(*theirs)
    out.backward()
    torch_out.backward()

    np.testing.assert_allclose(out.data, torch_out.item(), rtol=1e-12)
    for o, t in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(o.grad, t.grad.numpy(), rtol=1e-9, atol=1e-14)


def test_broadcasting_expression_matches_pytorch():
    rng = np.random.default_rng(1)

    def expression(a, b, c):
        return (((a @ b).sigmoid() * c + a.sum(axis=1, keepdims=True)) / 3.0).exp().mean()

    assert_expression_matches_pytorch(
        expression, [rng.normal(size=(4, 3)), rng.normal(size=(3, 2)), rng.normal(size=(2,))]
    )


def test_log_mean_over_an_axis_and_number_divided_by_tensor_match_pytorch():
    rng = np.random.default_rng(3)

    def expression(a, c):
        return ((2.0 / (a * a + 1.0)).log().mean(axis=0) * c - a**3).sum()

    assert_expression_matches_pytorch(expression, [rng.normal(size=(4, 3)), rng.normal(size=(3,))])


# ---------------------------------------------------------------------------- loss


def assert_bce_matches_pytorch(z, y, pos_weight):
    logits = Tensor(z, requires_grad=True)
    loss = bce_with_logits(logits, y, pos_weight=pos_weight)
    loss.backward()

    torch_logits = as_torch(z, requires_grad=True)
    torch_loss = F.binary_cross_entropy_with_logits(
        torch_logits, as_torch(y), pos_weight=as_torch(pos_weight)
    )
    torch_loss.backward()

    np.testing.assert_allclose(loss.data, torch_loss.item(), rtol=1e-12)
    np.testing.assert_allclose(logits.grad, torch_logits.grad.numpy(), rtol=1e-9, atol=1e-14)


def test_bce_with_logits_matches_pytorch_at_extreme_logits():
    z = np.array([[800.0], [-800.0], [40.0], [-40.0], [0.0], [3.0]])
    y = np.array([[0.0], [1.0], [1.0], [0.0], [1.0], [0.0]])

    assert_bce_matches_pytorch(z, y, pos_weight=2.5)


def test_bce_with_logits_matches_pytorch_for_targets_between_zero_and_one():
    rng = np.random.default_rng(4)

    assert_bce_matches_pytorch(
        rng.normal(scale=3.0, size=(12, 1)), rng.random((12, 1)), pos_weight=2.5
    )


# ---------------------------------------------------------------------- optimisers


def paths(make_ours, make_theirs, steps=25, second_joins_at=0):
    """Minimise the same quadratic with our optimiser and PyTorch's, recording every step.

    Two parameters are optimised. Until step `second_joins_at` the loss leaves
    the second one out, so it has no gradient on those steps.
    """
    rng = np.random.default_rng(2)
    starts = [rng.normal(size=(5, 3)), rng.normal(size=(4,))]
    targets = [rng.normal(size=(5, 3)), rng.normal(size=(4,))]

    ours = [Tensor(s.copy(), requires_grad=True) for s in starts]
    theirs = [as_torch(s, requires_grad=True) for s in starts]
    torch_targets = [as_torch(t) for t in targets]
    optimizer, torch_optimizer = make_ours(ours), make_theirs(theirs)

    def loss(params, goals, step):
        total = ((params[0] - goals[0]) ** 2).sum()
        if step >= second_joins_at:
            total = total + ((params[1] - goals[1]) ** 2).sum()
        return total

    history = []
    for step in range(steps):
        optimizer.zero_grad()
        loss(ours, targets, step).backward()
        optimizer.step()

        torch_optimizer.zero_grad()
        loss(theirs, torch_targets, step).backward()
        torch_optimizer.step()

        history.append(([p.data.copy() for p in ours], [p.detach().numpy().copy() for p in theirs]))
    return starts, history


def assert_same_path(starts, history):
    for step, (ours, theirs) in enumerate(history, start=1):
        for o, t in zip(ours, theirs, strict=True):
            np.testing.assert_allclose(o, t, rtol=1e-9, atol=1e-14, err_msg=f"after step {step}")
    for start, end in zip(starts, history[-1][0], strict=True):
        assert not np.allclose(start, end)  # every parameter did move


ADAM_SETTINGS = [
    pytest.param({}, id="defaults"),
    pytest.param({"weight_decay": 0.1}, id="weight_decay"),
    pytest.param({"betas": (0.8, 0.95), "eps": 1e-3}, id="betas_and_eps"),
]


@pytest.mark.parametrize("settings", ADAM_SETTINGS)
def test_adam_matches_pytorch_at_every_step(settings):
    starts, history = paths(
        lambda params: Adam(params, lr=0.05, **settings),
        lambda params: torch.optim.Adam(params, lr=0.05, **settings),
    )

    assert_same_path(starts, history)


def test_adam_matches_pytorch_when_a_parameter_has_no_gradient_at_first():
    starts, history = paths(
        lambda params: Adam(params, lr=0.05),
        lambda params: torch.optim.Adam(params, lr=0.05),
        second_joins_at=3,
    )

    assert_same_path(starts, history)


def test_sgd_matches_pytorch_at_every_step():
    starts, history = paths(
        lambda params: SGD(params, lr=0.05),
        lambda params: torch.optim.SGD(params, lr=0.05),
    )

    assert_same_path(starts, history)


def test_sgd_matches_pytorch_when_a_parameter_has_no_gradient_at_first():
    starts, history = paths(
        lambda params: SGD(params, lr=0.05),
        lambda params: torch.optim.SGD(params, lr=0.05),
        second_joins_at=3,
    )

    assert_same_path(starts, history)
