"""Optimiser behaviour that can be stated without a reference library."""

import numpy as np

from fraudnet.engine import SGD, Adam, Tensor


def test_sgd_step_is_learning_rate_times_gradient():
    p = Tensor([1.0, -2.0, 3.0], requires_grad=True)
    (p * p).sum().backward()  # gradient 2p = [2, -4, 6]

    SGD([p], lr=0.1).step()

    np.testing.assert_allclose(p.data, [0.8, -1.6, 2.4])


def test_adam_first_step_moves_every_parameter_by_the_learning_rate():
    """After bias correction the first step is lr * grad / |grad|: the size of the
    gradient cancels and only its sign is left."""
    p = Tensor([1.0, 1.0, 1.0], requires_grad=True)
    (p * np.array([0.001, -5.0, 300.0])).sum().backward()

    Adam([p], lr=0.1).step()

    np.testing.assert_allclose(p.data, [0.9, 1.1, 0.9], atol=1e-5)


def test_a_parameter_without_a_gradient_is_left_alone():
    for make in (lambda params: SGD(params, lr=0.1), lambda params: Adam(params, lr=0.1)):
        used = Tensor([1.0], requires_grad=True)
        unused = Tensor([1.0], requires_grad=True)
        optimizer = make([used, unused])

        (used * 2.0).sum().backward()
        optimizer.step()

        assert used.data[0] < 1.0
        assert unused.data[0] == 1.0


def test_adam_counts_steps_separately_for_each_parameter():
    """A parameter that joins late takes the same first step as any other.

    Bias correction depends on how many updates a parameter has had. If the
    count were shared, the late parameter's first step would be corrected as if
    it were its fourth and would come out too small.
    """
    early = Tensor([1.0], requires_grad=True)
    late = Tensor([1.0], requires_grad=True)
    optimizer = Adam([early, late], lr=0.1)

    for _ in range(3):
        optimizer.zero_grad()
        (early * 2.0).sum().backward()
        optimizer.step()
    optimizer.zero_grad()
    (late * 2.0).sum().backward()
    optimizer.step()

    np.testing.assert_allclose(late.data, [0.9], atol=1e-6)
