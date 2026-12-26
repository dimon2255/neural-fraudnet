"""Training the engine's network on more rows than fit in one batch.

Milestone 1 trained on 400 points in a single batch. Real data needs three
additions, and this module is those three: mini-batches, a pass structure
(epochs), and a measurement on rows the network did not train on.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .data.batches import iterate_minibatches
from .engine import Module, Tensor, bce_with_logits
from .engine.optim import Optimizer
from .metrics import average_precision

__all__ = [
    "EpochResult",
    "evaluate",
    "fit",
    "predict_logits",
    "should_stop",
    "train_one_epoch",
]

# Rows scored per forward pass when no gradient is needed. It only bounds memory.
_SCORING_BATCH = 8192


@dataclass(frozen=True)
class EpochResult:
    """What one pass over the training data produced."""

    epoch: int
    train_loss: float  # mean loss the optimiser saw, class weight included
    validation_loss: float  # mean unweighted loss on held-out rows
    validation_average_precision: float
    seconds: float


def predict_logits(model: Module, x: np.ndarray) -> np.ndarray:
    """Score every row of `x`. Returns raw scores (logits) of shape (rows, 1)."""
    chunks = [
        model(Tensor(x[start : start + _SCORING_BATCH])).data
        for start in range(0, len(x), _SCORING_BATCH)
    ]
    return np.concatenate(chunks, axis=0)


def train_one_epoch(
    model: Module,
    optimizer: Optimizer,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
    pos_weight: float = 1.0,
) -> float:
    """One pass over the training rows in shuffled mini-batches.

    Each batch is one turn of the loop from milestone 1: forward pass, loss,
    backward pass, update. Returns the mean loss over the rows, measured
    before each update, so it slightly overstates the loss of the final weights.
    """
    total = 0.0
    for x_batch, y_batch in iterate_minibatches(x, y, batch_size, rng):
        optimizer.zero_grad()
        loss = bce_with_logits(model(Tensor(x_batch)), y_batch, pos_weight=pos_weight)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x_batch)
    return total / len(x)


def evaluate(model: Module, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Mean loss and average precision on rows the network is not training on.

    The loss here carries no class weight, whatever weight training used, so
    numbers from runs with different weights can be compared.
    """
    logits = predict_logits(model, x)
    loss = bce_with_logits(Tensor(logits), y).item()
    return loss, average_precision(y, logits)


def should_stop(scores: Sequence[float], patience: int) -> bool:
    """Decide whether training has stopped improving.

    `scores` holds the validation score after each epoch so far, oldest first;
    higher is better. Training should stop when the last `patience` epochs all
    failed to beat the best score from before them. A score equal to the
    earlier best is not an improvement.

    With patience 2:

        [0.5, 0.4, 0.3]       stop: two epochs in a row without beating 0.5
        [0.5, 0.4, 0.6]       go on: the last epoch beat 0.5
        [0.5, 0.4]            go on: only one epoch has failed so far

    Why stop at all: a network keeps fitting the training rows for as long as
    it trains, and past some point it fits their accidents instead of the
    pattern. The training loss keeps falling while the validation score stalls
    or drops. Stopping there, and keeping the weights from the best epoch, is
    the cheapest guard against that.

    EXERCISE 4. Return True or False. Split `scores` into the last `patience`
    values and everything before them (slices with a negative index do this).
    If nothing comes before them, there is no earlier best to compare with, so
    training goes on.
    The tests in tests/test_exercises_3_and_4.py tell you when it is right.
    """

    before, after = np.split(scores, [-patience])

    if before.size == 0:
        return False

    max_before = np.max(before)
    max_after = np.max(after)

    return bool(max_before >= max_after)


def fit(
    model: Module,
    optimizer: Optimizer,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    rng: np.random.Generator,
    pos_weight: float = 1.0,
    patience: int | None = None,
    report: Callable[[EpochResult], None] | None = None,
) -> list[EpochResult]:
    """Train for up to `epochs` passes, measuring on the validation rows after each.

    `rng` decides the order of the rows in every epoch, so one seed reproduces
    a run exactly. `report`, if given, is called with each epoch's result as
    soon as it is known.

    Without `patience` every epoch runs and the model ends with the weights of
    the last one. With `patience`, training ends as soon as `should_stop` says
    the validation average precision has stopped improving, and the model is
    left with the weights of its best epoch, the first one if several tie.
    """
    history: list[EpochResult] = []
    best_score = -np.inf
    best_weights: list[np.ndarray] | None = None

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_loss = train_one_epoch(
            model, optimizer, x_train, y_train, batch_size, rng, pos_weight
        )
        validation_loss, validation_ap = evaluate(model, x_validation, y_validation)
        result = EpochResult(
            epoch=epoch,
            train_loss=train_loss,
            validation_loss=validation_loss,
            validation_average_precision=validation_ap,
            seconds=time.perf_counter() - started,
        )
        history.append(result)
        if report is not None:
            report(result)

        if patience is not None:
            if validation_ap > best_score:
                best_score = validation_ap
                best_weights = [p.data.copy() for p in model.parameters()]
            if should_stop([r.validation_average_precision for r in history], patience):
                break

    if best_weights is not None:
        for parameter, weights in zip(model.parameters(), best_weights, strict=True):
            parameter.data = weights
    return history
