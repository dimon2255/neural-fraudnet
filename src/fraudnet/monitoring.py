"""Has the world moved since the model was measured?

A model is measured once, on the rows that were there at the time. It is then
used on rows that come later, and nobody tells it when those stop looking
like the ones it was measured on. Milestone 4 met this inside the dataset
itself: fraud was rarer in the last twelve hours than in the twelve before.

The labels that would show a model getting worse arrive late. A fraud is
often reported weeks after the payment. What a service does see at once is
its own output. If the probabilities it hands out stop being spread the way
they were on the validation part, something has changed: the payments, the
way a feature is computed upstream, or the model that was deployed. That
does not say the model is wrong now. It says the measurement that was made
no longer describes what the model is doing, and somebody should look.

`ScoreMonitor` keeps the count. It sorts every probability the service gives
out into the bands of the reliability table (`evaluation.calibration.BANDS`)
and compares the shares with those of the validation part, which
`evaluation.json` already holds. `population_stability_index` turns the two
sets of shares into one number.

This module needs NumPy alone. It is used by `serve.py`, behind the
`--drift` switch of `python -m fraudnet.serve`.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import numpy as np

from .evaluation.calibration import BANDS, reliability_table

__all__ = ["ScoreMonitor", "population_stability_index"]


def population_stability_index(reference, observed, floor: float = 1e-4) -> float:
    """One number for how far the shares of `observed` have moved from those of `reference`.

    Both arguments are counts per band, in the same order: how many rows fell
    in each band then, and how many now. The two totals may differ, so each
    count is first turned into a share of its own total. Then, summed over
    the bands:

        index = sum of (observed share - reference share) * ln(observed share / reference share)

    Each term is zero when the two shares are equal and positive otherwise:
    the difference and the logarithm always have the same sign. So the index
    is 0 for two identical spreads and grows as they move apart, whichever
    way a band moved.

    A band that is empty on one side would put a zero inside the logarithm.
    A share below `floor` is therefore raised to `floor` before the formula
    is applied, on both sides.

    The index comes from credit scoring, where a common rule of thumb reads
    below 0.1 as "no real change" and above 0.25 as "look into it". Those two
    numbers are a habit of that field. Nothing in this project measured them.

    EXERCISE 10. Return the index as a plain float. `np.asarray(...,
    dtype=np.float64)` turns a list of counts into an array, `np.maximum`
    takes the larger of two values element by element, and `np.log` is the
    natural logarithm.
    The tests in tests/test_exercises_9_and_10.py tell you when it is right.
    """

    reference_array = np.asarray(reference, dtype=np.float64)
    observed_array = np.asarray(observed, dtype=np.float64)

    reference_share = np.maximum(reference_array / np.sum(reference_array), floor)
    observed_share = np.maximum(observed_array / np.sum(observed_array), floor)

    return float(
        np.sum((observed_share - reference_share) * np.log(observed_share / reference_share))
    )


class ScoreMonitor:
    """Counts the probabilities a service has given out, band by band.

    `reference` is the number of validation rows in each band of
    `evaluation.calibration.BANDS`, taken after the correction, which is the
    probability the service gives out.

    A web server answers several requests at once, each on its own thread,
    and adding to a count is not one step: two threads can both read the old
    number and both write back that number plus their own share, losing one
    of the two. The lock makes each update, and each reading, happen whole.
    """

    def __init__(self, reference: Sequence[int]) -> None:
        self._reference = np.asarray(reference, dtype=np.int64)
        if self._reference.shape != (len(BANDS) - 1,):
            raise ValueError(
                f"the reference needs one count for each of the {len(BANDS) - 1} bands"
            )
        if (self._reference < 0).any() or self._reference.sum() == 0:
            raise ValueError("the reference counts cannot be negative, and cannot all be zero")
        self._served = np.zeros_like(self._reference)
        self._lock = threading.Lock()

    @classmethod
    def from_validation(cls, validation: dict) -> ScoreMonitor:
        """Take the reference from the validation measurements of an `evaluation.json`."""
        bands = validation["calibration"]["corrected"]["bands"]
        edges = (*(band["low"] for band in bands), bands[-1]["high"])
        if edges != BANDS:
            raise ValueError(
                f"the evaluation sorted its probabilities into the bands {edges}, "
                f"but this code now uses {BANDS}"
            )
        return cls([band["rows"] for band in bands])

    def record(self, probabilities) -> None:
        """Add the probabilities of one answered request to the counts."""
        p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        # The table is used only for its row counts, so that these rows are
        # sorted into bands by the very code that sorted the validation rows.
        # It asks for labels, which a service does not have; zeros stand in.
        counts = np.array([band.rows for band in reliability_table(np.zeros(p.size), p)])
        with self._lock:
            self._served += counts

    def report(self) -> dict:
        """The two spreads side by side, and the index that compares them.

        The index is None until a transaction has been scored: there is
        nothing to compare yet.
        """
        with self._lock:
            served = self._served.copy()
        reference_rows, served_rows = int(self._reference.sum()), int(served.sum())
        index = None
        if served_rows:
            index = float(population_stability_index(self._reference, served))
        return {
            "reference": "the validation part, after the correction of the probabilities",
            "reference_rows": reference_rows,
            "served_rows": served_rows,
            "bands": [
                {
                    "low": low,
                    "high": high,
                    "reference_share": float(reference / reference_rows),
                    "served_share": float(count / served_rows) if served_rows else None,
                }
                for low, high, reference, count in zip(
                    BANDS[:-1], BANDS[1:], self._reference.tolist(), served.tolist(), strict=True
                )
            ],
            "population_stability_index": index,
        }
