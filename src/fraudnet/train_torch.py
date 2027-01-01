"""Train the PyTorch network on the credit card data.

    python -m fraudnet.data.creditcard           # once: download and verify the file
    python -m fraudnet.train_torch               # train with the defaults
    python -m fraudnet.train_torch --resume      # continue a run that was interrupted

This is `train_engine` with the engine replaced by PyTorch: the same data,
the same architecture, the same optimiser settings and the same measurements.
What the two scripts share is in `runs.py`, and their `metrics.json` files
have the same layout.

Each run writes three files to its run folder: `metrics.json`, `model.pt`
(the weights it kept and the scaler) and `checkpoint.pt` (what it needs in
order to continue). The same seed gives the same run.

Only the training and validation parts of the data are used here. The test
part is split off and only its row count is read, so that the choices made
while training cannot be tuned to it.
"""

from __future__ import annotations

import argparse
import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .data.pipeline import PreparedData
from .metrics import confusion_counts
from .pytorch.model import TorchMLP
from .pytorch.saving import load_checkpoint, save_checkpoint, save_model
from .pytorch.schedule import SCHEDULES, make_schedule
from .pytorch.training import Progress, ShuffledBatches, fit, make_optimizer, predict_logits
from .runs import (
    EPOCH_HEADER,
    add_shared_arguments,
    kept_epoch,
    load_data,
    print_data,
    print_epoch,
    print_result,
    remove_summary,
    resolve_pos_weight,
    settings_of,
    summarise,
    write_summary,
)

__all__ = ["fingerprint", "main", "parse_args", "train"]

# Flags that a resumed run may be given differently from the run it continues.
_NOT_COMPARED = ("resume", "run_dir", "data")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_shared_arguments(parser, run_dir=Path("runs") / "torch")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="where the arithmetic runs; a network this small is faster on the processor",
    )
    parser.add_argument(
        "--float64",
        action="store_true",
        help="64-bit numbers, as in the engine, instead of PyTorch's usual 32-bit",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="share of hidden values dropped at each training step (exercise 5)",
    )
    parser.add_argument(
        "--schedule",
        choices=SCHEDULES,
        default="constant",
        help="how the learning rate changes during the run (exercise 6)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the checkpoint in the run folder, with otherwise the same settings",
    )
    return parser.parse_args(argv)


def fingerprint(data: PreparedData) -> str:
    """A code that changes when any training or validation value changes.

    It goes into the checkpoint, so that a run is continued only on the rows
    it was started on. Only the two parts a run uses are read here. The test
    part is not: it stays held back, and it has no effect on training.
    """
    digest = hashlib.sha256()
    for part in (data.train, data.validation):
        for array in (part.x, part.y):
            # The shape and the number type go in too: the same bytes cut
            # into rows of another length would be other data.
            digest.update(f"{array.shape} {array.dtype.str} ".encode())
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def train(args: argparse.Namespace, data: PreparedData | None = None) -> dict:
    """Run one training and return its summary, the content of metrics.json."""
    if data is None:
        data = load_data(args)
    train_part, validation = data.train, data.validation
    pos_weight = resolve_pos_weight(args.pos_weight, train_part.y)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "--device cuda was asked for, but this PyTorch finds no graphics processor it can use."
        )
    device = torch.device(args.device)
    dtype = torch.float64 if args.float64 else torch.float32

    print_data(data)
    print(
        f"pos_weight {pos_weight:.4g}, seed {args.seed}, hidden layers {list(args.hidden)}, "
        f"{args.device}, {'64' if args.float64 else '32'}-bit"
    )

    # One generator, in the engine's fixed order of use: first the starting
    # weights, then the shuffling of every epoch. Dropout draws from PyTorch's
    # global generator instead, so that one is seeded too.
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    model = TorchMLP(
        in_features=train_part.x.shape[1],
        hidden_sizes=args.hidden,
        dropout=args.dropout,
        generator=generator,
    ).to(device=device, dtype=dtype)
    optimizer = make_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    def tensor(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(device=device, dtype=dtype)

    batches = ShuffledBatches(
        tensor(train_part.x), tensor(train_part.y), args.batch_size, generator
    )
    x_validation, y_validation = tensor(validation.x), tensor(validation.y)
    scheduler = make_schedule(optimizer, args.schedule, len(batches), args.epochs)

    # A run may only be continued under the settings it was started with, and
    # on the rows it was started on. What is compared is what decides the
    # run's numbers. The two paths do not: they say where the run folder and
    # the data file are, and a run that was only moved is still the same run.
    # The data is compared by a fingerprint of its rows instead of by its path.
    settings = {key: value for key, value in settings_of(args).items() if key not in _NOT_COMPARED}
    settings["prepared_data"] = fingerprint(data)
    checkpoint_path = args.run_dir / "checkpoint.pt"
    state = {"model": model, "optimizer": optimizer, "scheduler": scheduler, "generator": generator}
    progress = Progress()
    if args.resume:
        if not checkpoint_path.exists():
            raise SystemExit(f"{checkpoint_path} not found: there is no run here to resume.")
        progress = load_checkpoint(checkpoint_path, settings=settings, **state)
        print(f"resuming after epoch {len(progress.history)}")

    args.run_dir.mkdir(parents=True, exist_ok=True)  # the checkpoints go here
    print(EPOCH_HEADER)
    history = fit(
        model,
        optimizer,
        batches,
        x_validation,
        y_validation,
        epochs=args.epochs,
        pos_weight=pos_weight,
        patience=args.patience,
        scheduler=scheduler,
        report=print_epoch,
        progress=progress,
        after_epoch=lambda progress: save_checkpoint(
            checkpoint_path, progress=progress, settings=settings, **state
        ),
    )

    # Without patience the model holds the last epoch's weights; with it, the best epoch's.
    kept = kept_epoch(history, args.patience)
    # A logit of 0 is a probability of 0.5: the cut a classifier uses by default.
    logits = predict_logits(model, x_validation).cpu().numpy()
    at_half = confusion_counts(validation.y, logits, threshold=0.0)
    print_result(kept, at_half, validation)

    summary = summarise(
        args,
        data,
        pos_weight,
        history,
        kept,
        at_half,
        implementation={
            "name": "pytorch",
            "version": torch.__version__,
            "device": args.device,
            "precision": "float64" if args.float64 else "float32",
        },
    )
    # In this order the folder never holds a summary of another model: the earlier
    # run's summary goes, then the model is replaced, then the new summary is written.
    remove_summary(args.run_dir)
    save_model(args.run_dir / "model.pt", model, data.standardizer)
    metrics_path = write_summary(args.run_dir, summary)
    print(f"wrote {metrics_path} and {args.run_dir / 'model.pt'}")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    train(parse_args(argv))


if __name__ == "__main__":
    main()
