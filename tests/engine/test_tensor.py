"""Behaviour of the automatic differentiation itself, beyond single operations."""

import numpy as np
import pytest

from fraudnet.engine import Tensor, bce_with_logits


def test_gradient_of_a_small_expression_by_hand():
    # L = (a * b + a) with a = 2, b = 3:  dL/da = b + 1 = 4,  dL/db = a = 2
    a = Tensor(2.0, requires_grad=True)
    b = Tensor(3.0, requires_grad=True)

    (a * b + a).backward()

    assert a.grad == 4.0
    assert b.grad == 2.0


def test_constants_get_no_gradient():
    a = Tensor([1.0, 2.0], requires_grad=True)
    constant = Tensor([3.0, 4.0])

    (a * constant).sum().backward()

    np.testing.assert_array_equal(a.grad, [3.0, 4.0])
    assert constant.grad is None


def test_result_of_constants_does_not_require_grad():
    out = Tensor([1.0, 2.0]) * Tensor([3.0, 4.0])

    assert out.requires_grad is False
    with pytest.raises(RuntimeError):
        out.sum().backward()


def test_backward_needs_a_single_number_or_an_explicit_gradient():
    a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = a * 2.0

    with pytest.raises(RuntimeError):
        out.backward()

    out.backward(np.array([1.0, 10.0, 100.0]))
    np.testing.assert_array_equal(a.grad, [2.0, 20.0, 200.0])


def test_gradient_is_a_private_copy_of_what_was_passed_in():
    a = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    seed = np.array([1.0, 1.0, 1.0])

    a.backward(seed)
    seed[0] = 100.0  # the caller reuses its array

    np.testing.assert_array_equal(a.grad, [1.0, 1.0, 1.0])


def test_leaf_gradients_accumulate_until_cleared():
    a = Tensor([1.0, 2.0], requires_grad=True)

    (a * 3.0).sum().backward()
    (a * 3.0).sum().backward()
    np.testing.assert_array_equal(a.grad, [6.0, 6.0])

    a.grad = None
    (a * 3.0).sum().backward()
    np.testing.assert_array_equal(a.grad, [3.0, 3.0])


def test_second_backward_through_the_same_graph_adds_exactly_once_more():
    a = Tensor([1.0, 2.0], requires_grad=True)
    loss = ((a * a) + a).sum()  # dL/da = 2a + 1 = [3, 5]

    loss.backward()
    loss.backward()

    np.testing.assert_array_equal(a.grad, [6.0, 10.0])


def test_numpy_array_on_the_left_still_builds_a_tensor():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    array = np.array([[5.0, -1.0], [2.0, 7.0]])
    assert not np.allclose(array @ a.data, a.data @ array)  # the pair must not commute

    # Subtraction, division and matrix multiplication give a different answer
    # with the operands swapped, so the values are checked, not only the type.
    results = {
        "add": (array + a, array + a.data),
        "sub": (array - a, array - a.data),
        "mul": (array * a, array * a.data),
        "div": (array / a, array / a.data),
        "matmul": (array @ a, array @ a.data),
    }
    for name, (out, expected) in results.items():
        assert isinstance(out, Tensor), name
        np.testing.assert_allclose(out.data, expected, err_msg=name)

    (array * a).sum().backward()
    np.testing.assert_array_equal(a.grad, array)


def test_relu_gradient_is_zero_at_exactly_zero():
    a = Tensor([-1.0, 0.0, 2.0], requires_grad=True)

    a.relu().sum().backward()

    np.testing.assert_array_equal(a.grad, [0.0, 0.0, 1.0])


def test_power_zero_has_zero_gradient_even_at_zero():
    # x^0 is the constant 1. The general formula n * x^(n - 1) would compute 0 * (1 / 0) here.
    a = Tensor([0.0, 1.0, 2.0], requires_grad=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        (a**0).sum().backward()

    np.testing.assert_array_equal(a.grad, [0.0, 0.0, 0.0])


def test_deep_graph_does_not_hit_the_recursion_limit():
    a = Tensor(1.0, requires_grad=True)
    out = a
    for _ in range(20_000):
        out = out + a

    out.backward()

    assert a.grad == 20_001.0


def test_matmul_rejects_vectors():
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0]) @ Tensor([[1.0], [2.0]])


def test_pow_rejects_a_tensor_exponent():
    with pytest.raises(TypeError):
        Tensor([1.0, 2.0]) ** Tensor([2.0, 2.0])


# ----------------------------------------------------------------------- loss


def naive_bce(logits: Tensor, targets: np.ndarray, pos_weight: float) -> Tensor:
    """The textbook formula, built from engine operations: sigmoid first, log second."""
    p = logits.sigmoid()
    per_example = -(pos_weight * targets * p.log() + (1.0 - targets) * (1.0 - p).log())
    return per_example.mean()


@pytest.mark.parametrize("pos_weight", [1.0, 7.5])
def test_bce_with_logits_equals_the_textbook_formula(pos_weight):
    rng = np.random.default_rng(3)
    targets = (rng.random((10, 1)) < 0.4).astype(np.float64)
    stable_in = Tensor(rng.normal(scale=2.0, size=(10, 1)), requires_grad=True)
    naive_in = Tensor(stable_in.data.copy(), requires_grad=True)

    stable = bce_with_logits(stable_in, targets, pos_weight)
    naive = naive_bce(naive_in, targets, pos_weight)
    stable.backward()
    naive.backward()

    np.testing.assert_allclose(stable.data, naive.data, rtol=1e-12)
    np.testing.assert_allclose(stable_in.grad, naive_in.grad, rtol=1e-10, atol=1e-14)


def test_bce_with_logits_survives_extreme_logits_where_the_textbook_formula_breaks():
    logits = Tensor([[800.0], [800.0], [-800.0], [-800.0]], requires_grad=True)
    targets = np.array([[1.0], [0.0], [1.0], [0.0]])

    # Overflow, division by zero and invalid results raise here instead of warning,
    # so the stable formulas are held to "never overflows", not only "right answer".
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        loss = bce_with_logits(logits, targets)
        loss.backward()

    # Confidently right costs 0; confidently wrong costs |z|. Mean of (0, 800, 800, 0).
    np.testing.assert_allclose(loss.data, 400.0)
    np.testing.assert_allclose(logits.grad, [[0.0], [0.25], [-0.25], [0.0]], atol=1e-300)

    with np.errstate(divide="ignore", invalid="ignore"):
        assert not np.isfinite(naive_bce(Tensor(logits.data), targets, 1.0).data)


def test_bce_with_logits_rejects_mismatched_shapes():
    logits = Tensor(np.zeros((4, 1)), requires_grad=True)

    with pytest.raises(ValueError):
        bce_with_logits(logits, np.zeros(4))
