"""Tests for the two pieces of the engine left as exercises.

Until an exercise is written its tests are reported as `xfail` (expected
failure). Once it is written correctly they are reported as `XPASS`; remove
the marker then, so the test guards the code from that point on.
"""

import numpy as np
import pytest

from fraudnet.engine import SGD, Tensor, check_gradients

exercise_1 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 1: Tensor.tanh is not written yet"
)
exercise_2 = pytest.mark.xfail(
    raises=NotImplementedError, reason="Exercise 2: SGD momentum is not written yet"
)


@exercise_1
def test_tanh_forward_matches_numpy():
    values = np.array([[-3.0, -0.5, 0.0], [0.5, 3.0, 20.0]])

    np.testing.assert_allclose(Tensor(values).tanh().data, np.tanh(values))


@exercise_1
def test_tanh_backward_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    a = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    weights = rng.normal(size=(3, 4))

    check_gradients(lambda: (a.tanh() * weights).sum(), [a])


@exercise_2
def test_sgd_momentum_matches_a_hand_written_reference():
    rng = np.random.default_rng(1)
    start, target = rng.normal(size=(4, 2)), rng.normal(size=(4, 2))
    lr, momentum = 0.05, 0.9

    param = Tensor(start.copy(), requires_grad=True)
    optimizer = SGD([param], lr=lr, momentum=momentum)
    for _ in range(10):
        optimizer.zero_grad()
        ((param - target) ** 2).sum().backward()
        optimizer.step()

    expected = start.copy()
    velocity = np.zeros_like(expected)
    for _ in range(10):
        grad = 2.0 * (expected - target)
        velocity = momentum * velocity + grad
        expected = expected - lr * velocity

    np.testing.assert_allclose(param.data, expected, rtol=1e-12)
