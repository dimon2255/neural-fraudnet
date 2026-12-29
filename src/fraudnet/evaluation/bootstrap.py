"""The bootstrap: how far would a measurement move on other rows?"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ["bootstrap_interval"]


def bootstrap_interval(
    statistic: Callable[[np.ndarray], float],
    rows: int,
    *,
    rounds: int,
    rng: np.random.Generator,
    level: float = 0.95,
) -> tuple[float, float]:
    """A range that a measurement would mostly stay in if the rows were drawn again.

    An average precision of 0.857 on the validation part is one number from
    one set of 47,445 rows. Twelve other hours of transactions would have
    given another number. How different? There is no second set to try, so
    the bootstrap makes pretend ones out of the rows at hand: draw as many
    rows as there are, at random and with replacement, so that some rows
    come up twice and others not at all. Measure on that sample. Do it many
    times, and the spread of the results shows how much the measurement
    depends on which rows happened to be there.

    `statistic` is the measurement. It is called with an array of row
    numbers, the sample, and returns one number: for example

        lambda chosen: average_precision(labels[chosen], scores[chosen])

    Because it is handed row numbers and not values, the same sample can
    index several arrays at once. That is how two models are compared on the
    same rows: `statistic` returns the difference between their scores, and
    an interval that lies wholly above zero says the first model is ahead on
    more than luck.

    The interval is the middle `level` of the results. For 0.95 that is from
    their 2.5% quantile to their 97.5% quantile.

    What this does not cover: it treats the rows as independent draws, and it
    only knows the rows it is given. It says nothing about how the measure
    would move on another day, or with another seed for the training.

    EXERCISE 8. Return the two ends as a tuple of floats, the lower one first.
    `rng.integers(0, rows, size=rows)` draws one sample of row numbers, with
    replacement. Call `statistic` once on each of `rounds` samples, collect
    the results, and `np.quantile(results, [lower, upper])` gives both ends;
    the docstring above says what `lower` and `upper` are for a given `level`.
    The tests in tests/test_exercises_7_and_8.py tell you when it is right.
    """

    results = []

    lower = (1 - level) / 2
    upper = 1 - ((1 - level) / 2)

    for _i in range(rounds):
        draw = rng.integers(0, rows, size=rows)
        results.append(statistic(draw))

    quants = np.quantile(results, [lower, upper])

    return tuple(map(float, quants))
