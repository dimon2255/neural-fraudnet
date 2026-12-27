"""Learning-rate schedules: changing the step size while training runs."""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

__all__ = ["SCHEDULES", "make_schedule", "warmup_cosine"]

SCHEDULES = ("constant", "warmup-cosine")

# The share of all updates spent warming up.
_WARMUP_SHARE = 0.05


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    """The factor to multiply the learning rate by at update number `step`.

    Until now every update used the same learning rate. A schedule changes it
    as training goes on, and this one has two phases.

    Warm-up. At the start the weights are random and Adam's running averages
    are still filling up, so the first steps are the least trustworthy. The
    factor therefore starts small and rises in equal steps to 1:

        step < warmup_steps:     (step + 1) / warmup_steps

    which is 1 / warmup_steps at step 0 and exactly 1 at the last warm-up step.

    Decay. From there the factor falls to 0 along half a cosine wave: slowly
    at first, fastest in the middle, slowly again at the end. Large steps
    early cover ground; small steps late settle into a minimum instead of
    bouncing around it. With

        progress = (step - warmup_steps) / (total_steps - warmup_steps)

    running from 0 to 1, the factor is

        0.5 * (1 + cos(pi * progress))

    which is 1 at progress 0, one half at progress 0.5 and 0 at progress 1.
    At `total_steps` and beyond, the factor stays 0.

    `step` counts updates from 0. You can rely on 0 < warmup_steps < total_steps.

    EXERCISE 6. Return the factor as a float. `math.cos` and `math.pi` are all
    it needs, and `min(progress, 1.0)` keeps the factor at 0 after the end.
    The tests in tests/pytorch/test_exercises_5_and_6.py tell you when it is right.
    """

    if step < warmup_steps:
        return (step + 1) / warmup_steps

    progress = (step - warmup_steps) / (total_steps - warmup_steps)

    progress = min(progress, 1.0)

    return 0.5 * (1 + math.cos(math.pi * progress))


def make_schedule(
    optimizer: Optimizer, name: str, steps_per_epoch: int, epochs: int
) -> LRScheduler | None:
    """Build the schedule called `name`, or None for a constant learning rate.

    A schedule here moves once per update, not once per epoch, so it needs the
    number of updates the whole run will make. The warm-up takes the first 5%
    of them, which is one epoch of a 20-epoch run.
    """
    if name == "constant":
        return None
    if name != "warmup-cosine":
        raise ValueError(f"unknown schedule {name!r}; choose one of {SCHEDULES}")

    total_steps = steps_per_epoch * epochs
    if total_steps < 2:
        raise ValueError("a schedule needs a run of at least two updates")
    warmup_steps = max(1, round(_WARMUP_SHARE * total_steps))
    # `LambdaLR` multiplies the optimiser's learning rate by whatever this
    # returns. It is called with the number of updates made so far.
    #
    # `float(...)` matters for resuming. A formula written with NumPy returns
    # NumPy's own kind of number, the learning rate would become one too, and
    # it would then be written into the checkpoint, which may hold only
    # tensors and plain Python values (see `saving.py`).
    return LambdaLR(optimizer, lambda step: float(warmup_cosine(step, warmup_steps, total_steps)))
