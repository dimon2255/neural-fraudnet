"""Why did this transaction score as it did?

A score alone is hard to act on. Someone who has to ring a cardholder, or
answer a complaint about a blocked payment, wants to know what the model
reacted to. For a network there is no table of weights to read that from: the
effect of one input depends on all the others.

A simple way to ask anyway is occlusion: hide one input and see how far the
score moves. Here "hiding" means setting the input to 0. The inputs are
scaled, so 0 is the average of that feature over the training rows: the
question becomes "what would the score have been, had this value been an
ordinary one?"

Two things to know when reading the answer:

- For a single linear layer the answer is exact and simple: the contribution
  of a feature is its weight times its value, and the contributions add up to
  the score minus the bias. For a network with hidden layers they do not add
  up to anything in particular, because hiding two inputs together can move
  the score by more, or less, than the two moves taken one at a time.
- It explains the model, not the world. A large contribution says the model
  leaned on that value. It does not say the value caused the fraud.

This module needs NumPy alone. It is used by `serving.py`, behind the
`--explain` switch of `python -m fraudnet.serve`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["occlusion_contributions"]


def occlusion_contributions(
    predict: Callable[[np.ndarray], np.ndarray], x: np.ndarray
) -> np.ndarray:
    """How far each feature of one transaction pushed its score.

    `x` is one transaction's scaled features, shape (features,). `predict`
    scores rows: given an array of shape (rows, features) it returns one
    logit per row, shape (rows,).

    Entry j of the result is

        (the score of x)  -  (the score of x with feature j set to 0)

    so a positive entry pushed the score towards fraud, a negative one
    pushed it away, and a feature that is already 0 contributes nothing.

    EXERCISE 9. Return an array of shape (features,). `predict` takes many
    rows at once, so every changed copy of `x` can be scored in one call:
    build a square array whose row j is `x` with entry j set to 0. `np.tile`
    repeats a row, and `np.fill_diagonal` writes one value along the
    diagonal of a square array, in place. `x` itself must not be changed.
    The tests in tests/test_exercises_9_and_10.py tell you when it is right.
    """

    occlusion_matrix = np.tile(x, (x.shape[-1], 1))

    original_score = predict(occlusion_matrix)[0]

    np.fill_diagonal(occlusion_matrix, 0)

    scores = predict(occlusion_matrix)

    return original_score - scores
