"""The second implementation: the same network, written with PyTorch.

`fraudnet.engine` computes every gradient itself. Here PyTorch does that, and
the code is about what a framework adds on top: a choice of device and
precision, layers that behave differently in training and in evaluation, and
checkpoints that let a run be resumed.

This package and the `fraudnet.train_torch` and `fraudnet.score_torch`
scripts are the only places that import PyTorch. The engine, the data code
and `fraudnet.train_engine` run without it. See docs/adr/004.
"""

from .model import Dropout, TorchMLP, copy_engine_weights
from .saving import load_checkpoint, load_model, save_checkpoint, save_model
from .schedule import make_schedule, warmup_cosine
from .training import (
    Progress,
    ShuffledBatches,
    evaluate,
    fit,
    make_optimizer,
    predict_logits,
    train_one_epoch,
)

__all__ = [
    "Dropout",
    "Progress",
    "ShuffledBatches",
    "TorchMLP",
    "copy_engine_weights",
    "evaluate",
    "fit",
    "load_checkpoint",
    "load_model",
    "make_optimizer",
    "make_schedule",
    "predict_logits",
    "save_checkpoint",
    "save_model",
    "train_one_epoch",
    "warmup_cosine",
]
