"""Training the PyTorch network: the loop of `fraudnet.training`, in PyTorch's terms.

The steps are the ones the engine's loop takes, in the same order: forward
pass, loss, backward pass, update. What changes is who does the work. PyTorch
computes the gradients and applies the update, and this module adds what a
framework makes possible: evaluation without gradient bookkeeping, a switch
between training and evaluation mode, and a run that can be continued from
where it stopped.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from ..metrics import average_precision
from ..training import EpochResult, should_stop

__all__ = [
    "Progress",
    "ShuffledBatches",
    "evaluate",
    "fit",
    "make_optimizer",
    "predict_logits",
    "train_one_epoch",
]

# Rows scored per forward pass when no gradient is needed. It only bounds memory.
_SCORING_BATCH = 8192

Batch = tuple[torch.Tensor, torch.Tensor]


class ShuffledBatches:
    """Every training row once per pass, in a fresh random order on each pass.

    Iterating over this object is one epoch. The rows are tensors that are
    already in memory, on the device the model is on, and a batch is made by
    picking rows out of them. PyTorch's `DataLoader` does the same job and
    also handles data that does not fit in memory, but it fetches rows one at
    a time, which measured four times slower here (see docs/adr/004).

    `generator` decides the order, so one seed reproduces a run. The last
    batch is smaller when `batch_size` does not divide the row count.
    """

    def __init__(
        self, x: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator
    ) -> None:
        if len(x) != len(y):
            raise ValueError(f"{len(x)} rows of features but {len(y)} rows of labels")
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.generator = generator

    def __len__(self) -> int:
        """The number of batches in one pass, which is the number of updates in an epoch."""
        return math.ceil(len(self.x) / self.batch_size)

    def __iter__(self) -> Iterator[Batch]:
        # The order is drawn on the processor, where the generator lives, and
        # then moved to wherever the rows are.
        order = torch.randperm(len(self.x), generator=self.generator).to(self.x.device)
        for start in range(0, len(order), self.batch_size):
            chosen = order[start : start + self.batch_size]
            yield self.x[chosen], self.y[chosen]


def make_optimizer(model: nn.Module, lr: float, weight_decay: float) -> Optimizer:
    """Adam, set up as the engine's Adam is.

    `weight_decay` here adds `weight_decay * weight` to each gradient, which
    is what `fraudnet.engine.Adam` does. PyTorch's `AdamW` applies the penalty
    in a different place and would be a different training method. The
    training script and the parity check both build their optimiser here, so
    the parity check covers the choice.
    """
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


@dataclass
class Progress:
    """How far a run has come. `fit` continues from it and a checkpoint stores it."""

    history: list[EpochResult] = field(default_factory=list)
    # The weights of the best epoch so far. Only kept when early stopping is on.
    best_weights: dict[str, torch.Tensor] | None = None


def train_one_epoch(
    model: nn.Module,
    optimizer: Optimizer,
    batches: Iterable[Batch],
    pos_weight: float = 1.0,
    scheduler: LRScheduler | None = None,
) -> float:
    """One pass over the training rows. Returns the mean loss over the rows.

    `batches` is anything that yields `(x_batch, y_batch)` pairs when iterated:
    a `ShuffledBatches`, or a PyTorch `DataLoader`.

    Compared with the engine's loop there are two additions. `model.train()`
    puts layers such as dropout into training mode. And a learning-rate
    schedule, if there is one, moves one step after every update.

    As in the engine, each batch's loss is measured before its update, so the
    mean slightly overstates the loss of the final weights.
    """
    model.train()
    total, rows = 0.0, 0
    for x_batch, y_batch in batches:
        optimizer.zero_grad()
        logits = model(x_batch)
        loss = F.binary_cross_entropy_with_logits(
            logits, y_batch, pos_weight=logits.new_tensor(pos_weight)
        )
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.item() * len(x_batch)
        rows += len(x_batch)
    return total / rows


def predict_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Score every row of `x`. Returns raw scores (logits) of shape (rows, 1).

    Two switches make this an evaluation and not a training step.
    `model.eval()` puts layers such as dropout into evaluation mode, and it
    stays that way until `model.train()` is called. `torch.no_grad()` tells
    PyTorch not to record the operations for a backward pass, which the
    engine has no way to do: it saves the memory and time of a graph that
    would never be used.
    """
    model.eval()
    with torch.no_grad():
        return torch.cat([model(chunk) for chunk in x.split(_SCORING_BATCH)])


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """Mean loss and average precision on rows the network is not training on.

    The loss carries no class weight, whatever weight training used, so
    numbers from runs with different weights can be compared. The average
    precision is computed by `fraudnet.metrics`, the same code that scores the
    engine's network.
    """
    logits = predict_logits(model, x)
    loss = F.binary_cross_entropy_with_logits(logits, y).item()
    return loss, average_precision(y.cpu().numpy(), logits.cpu().numpy())


def fit(
    model: nn.Module,
    optimizer: Optimizer,
    batches: Iterable[Batch],
    x_validation: torch.Tensor,
    y_validation: torch.Tensor,
    *,
    epochs: int,
    pos_weight: float = 1.0,
    patience: int | None = None,
    scheduler: LRScheduler | None = None,
    report: Callable[[EpochResult], None] | None = None,
    progress: Progress | None = None,
    after_epoch: Callable[[Progress], None] | None = None,
) -> list[EpochResult]:
    """Train until `epochs` passes are done, measuring on the validation rows after each.

    Without `patience` every epoch runs and the model ends with the weights of
    the last one. With `patience`, training ends as soon as `should_stop` says
    the validation average precision has stopped improving, and the model is
    left with the weights of its best epoch, the first one if several tie.
    That is the rule of the engine's `fit`, and `should_stop` is the same
    function.

    `progress` is where a run left off; training continues from the epoch
    after its last one. `after_epoch` is called at the end of every epoch with
    the progress so far, which is the moment to write a checkpoint.
    """
    progress = Progress() if progress is None else progress
    history = progress.history

    while len(history) < epochs:
        scores = [result.validation_average_precision for result in history]
        if patience is not None and scores and should_stop(scores, patience):
            break

        started = time.perf_counter()
        train_loss = train_one_epoch(model, optimizer, batches, pos_weight, scheduler)
        validation_loss, validation_ap = evaluate(model, x_validation, y_validation)
        result = EpochResult(
            epoch=len(history) + 1,
            train_loss=train_loss,
            validation_loss=validation_loss,
            validation_average_precision=validation_ap,
            seconds=time.perf_counter() - started,
        )
        history.append(result)

        if patience is not None and validation_ap > max(scores, default=-math.inf):
            # `state_dict()` hands out the live weights, which the next update
            # will change. A copy is what freezes this epoch.
            progress.best_weights = {
                name: weights.detach().clone() for name, weights in model.state_dict().items()
            }
        if report is not None:
            report(result)
        if after_epoch is not None:
            after_epoch(progress)

    if progress.best_weights is not None:
        model.load_state_dict(progress.best_weights)
    return history
