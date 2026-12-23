"""Every operation, checked twice.

A gradient check proves that an operation's backward function matches its
forward function. It cannot notice a forward function that computes the wrong
thing consistently, so every case is also compared with plain NumPy.
"""

import numpy as np
import pytest

from fraudnet.engine import MLP, Tensor, bce_with_logits, check_gradients


def make_inputs(rng, shapes, positive=False):
    """Random inputs kept at least 0.1 away from zero (ReLU has a kink there)."""
    inputs = []
    for shape in shapes:
        data = rng.normal(size=shape)
        data = data + 0.1 * np.where(data >= 0, 1.0, -1.0)
        if positive:
            data = np.abs(data) + 0.5
        inputs.append(Tensor(data, requires_grad=True))
    return inputs


def np_sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))


def shared_result_left(a):
    h = a * 2.0  # an intermediate result used three times, at different depths of the graph
    return h + (h.sigmoid() * h).exp()


def shared_result_right(a):
    h = a * 2.0
    return (h * h.sigmoid()).exp() + h


def np_shared_result(a):
    h = a * 2.0
    return h + np.exp(np_sigmoid(h) * h)


# name, input shapes, function under test, inputs must be positive, NumPy reference.
# Reference None means the function itself, applied to plain arrays, is the reference.
CASES = [
    ("add", [(3, 4), (3, 4)], lambda a, b: a + b, False, None),
    ("add_broadcast_row", [(3, 4), (4,)], lambda a, b: a + b, False, None),
    ("add_broadcast_both", [(3, 1), (1, 4)], lambda a, b: a + b, False, None),
    ("add_broadcast_new_and_stretched_axis", [(2, 3, 4), (3, 1)], lambda a, b: a + b, False, None),
    ("mul_broadcast_new_and_stretched_axis", [(3, 1), (2, 3, 4)], lambda a, b: a * b, False, None),
    ("add_zero_dim", [(3, 4), ()], lambda a, b: a + b, False, None),
    ("add_python_numbers", [(3, 4)], lambda a: 2.5 + a + 1.0, False, None),
    ("sub_broadcast", [(3, 4), (4,)], lambda a, b: a - b, False, None),
    ("rsub", [(3, 4)], lambda a: 1.0 - a, False, None),
    ("neg", [(3, 4)], lambda a: -a, False, None),
    ("mul", [(3, 4), (3, 4)], lambda a, b: a * b, False, None),
    ("mul_broadcast_column", [(3, 4), (3, 1)], lambda a, b: a * b, False, None),
    ("div", [(3, 4), (4,)], lambda a, b: a / b, True, None),
    ("rdiv", [(3, 4)], lambda a: 2.0 / a, True, None),
    ("pow_3", [(3, 4)], lambda a: a**3, False, None),
    ("pow_half", [(3, 4)], lambda a: a**0.5, True, None),
    ("pow_negative", [(3, 4)], lambda a: a**-2, True, None),
    ("pow_0", [(3, 4)], lambda a: a**0, False, None),
    ("matmul", [(3, 4), (4, 2)], lambda a, b: a @ b, False, None),
    ("sum_all", [(3, 4)], lambda a: a.sum(), False, None),
    ("sum_axis0", [(3, 4)], lambda a: a.sum(axis=0), False, None),
    ("sum_axis1_keepdims", [(3, 4)], lambda a: a.sum(axis=1, keepdims=True), False, None),
    ("sum_negative_axis", [(3, 4)], lambda a: a.sum(axis=-1), False, None),
    ("sum_two_axes", [(2, 3, 4)], lambda a: a.sum(axis=(0, 2)), False, None),
    ("mean_all", [(3, 4)], lambda a: a.mean(), False, None),
    ("mean_axis0", [(3, 4)], lambda a: a.mean(axis=0), False, None),
    ("mean_axis1_keepdims", [(3, 4)], lambda a: a.mean(axis=1, keepdims=True), False, None),
    ("mean_two_axes", [(2, 3, 4)], lambda a: a.mean(axis=(0, 2)), False, None),
    ("relu", [(3, 4)], lambda a: a.relu(), False, lambda a: np.maximum(a, 0.0)),
    ("sigmoid", [(3, 4)], lambda a: a.sigmoid(), False, np_sigmoid),
    ("exp", [(3, 4)], lambda a: a.exp(), False, np.exp),
    ("log", [(3, 4)], lambda a: a.log(), True, np.log),
    ("same_tensor_used_three_times", [(3, 4)], lambda a: a * a + a, False, None),
    ("diamond", [(3, 4), (3, 4)], lambda a, b: (a + b) * (a - b), False, None),
    # These two fail if backward() visits a result before all of its uses have reported.
    ("shared_result_left", [(3, 4)], shared_result_left, False, np_shared_result),
    ("shared_result_right", [(3, 4)], shared_result_right, False, np_shared_result),
]

all_cases = pytest.mark.parametrize(
    ("shapes", "fn", "positive", "reference"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)


@all_cases
def test_forward_matches_numpy(shapes, fn, positive, reference):
    rng = np.random.default_rng(0)
    inputs = make_inputs(rng, shapes, positive)

    expected = (reference or fn)(*[t.data.copy() for t in inputs])

    np.testing.assert_allclose(fn(*inputs).data, expected, rtol=1e-12)


@all_cases
def test_backward_matches_numerical_gradient(shapes, fn, positive, reference):
    rng = np.random.default_rng(0)
    inputs = make_inputs(rng, shapes, positive)

    # Collapse the output to one number with fixed random weights, not a plain
    # sum, so a gradient that lands on the wrong element is caught too.
    weights = rng.normal(size=fn(*inputs).shape)

    check_gradients(lambda: (fn(*inputs) * weights).sum(), inputs)


@pytest.mark.parametrize("pos_weight", [1.0, 7.5])
def test_bce_with_logits_gradient(pos_weight):
    rng = np.random.default_rng(1)
    logits = Tensor(rng.normal(scale=3.0, size=(8, 1)), requires_grad=True)
    targets = (rng.random((8, 1)) < 0.4).astype(np.float64)

    check_gradients(lambda: bce_with_logits(logits, targets, pos_weight), [logits])


def test_whole_network_gradient():
    """End to end: every weight and bias of a small MLP, through the loss."""
    rng = np.random.default_rng(2)
    model = MLP(in_features=5, hidden_sizes=[6, 4], rng=rng)
    for p in model.parameters():  # non-zero biases, so no ReLU input sits on the kink
        p.data += rng.normal(scale=0.1, size=p.shape)
    x = Tensor(rng.normal(size=(7, 5)))
    targets = (rng.random((7, 1)) < 0.5).astype(np.float64)

    check_gradients(lambda: bce_with_logits(model(x), targets, pos_weight=3.0), model.parameters())
