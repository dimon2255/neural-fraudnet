# ADR 004: The PyTorch model, and how it is tied to the engine

## Status

Accepted, 2026-12-26.

## Context

[ADR 001](001-build-the-network-twice.md) decided to build the network twice: once from scratch in NumPy, and once in PyTorch "with full tooling". Milestones 1 and 2 built the engine and trained it on real transactions. Milestone 3 adds the PyTorch side, and three questions had to be settled first.

1. **How to show that the two implementations agree on the real problem.** Milestone 1 compares single operations and 25 optimiser steps on small arrays. That does not show that a whole training run on 144,786 rows comes out the same.
2. **What "full tooling" means for a network this small**, and which PyTorch habits carry their weight here.
3. **Where PyTorch may be imported.** Until now NumPy was the only library the code needed at run time, and PyTorch appeared only in tests.

Some of the answers depend on measurements, so these were taken before any code was written, with a one-off script outside the repository. The machine is a Windows laptop with 20 processor threads and an NVIDIA RTX A1000 graphics processor with 6 GB of memory; the versions are Python 3.12.1, NumPy 2.5.5 and PyTorch 2.14.1. Each figure is for the default network (hidden layers of 32 and 16) on the 144,786 training rows, in batches of 512.

| Question | Measurement |
|---|---|
| Does PyTorch in 64-bit follow the engine, given the same starting weights and the same batches? | After 20 epochs, which is 5,660 updates, the largest difference in any weight was 3.3e-16 and the largest relative difference in an epoch's training loss was 4.9e-16. The validation average precision was identical in every epoch. |
| Does PyTorch in 32-bit follow it? | Only roughly. After 20 epochs the largest difference in a weight was 0.078, and the validation average precision differed by 0.00014. |
| Time for one epoch of training, engine | 0.12 seconds |
| Time for one epoch of training, PyTorch on the processor | 0.27 seconds with PyTorch's default of 20 threads, 0.18 seconds with one thread |
| Time for one epoch of training, PyTorch on the graphics processor | 0.36 seconds |
| Time for one epoch of training, PyTorch through a `DataLoader` over a `TensorDataset` | 1.17 seconds |

The [milestone 3 progress record](../PROGRESS-m3-pytorch-model.md) repeats these measurements with the finished code.

## Decision

1. **PyTorch is confined to the `fraudnet.pytorch` package and the `fraudnet.train_torch` script.** The engine, the data code, `training.py` and `train_engine.py` still import and run with NumPy alone. A test imports them in a fresh interpreter and fails if PyTorch was loaded. PyTorch stays out of the dependency list in `pyproject.toml` and is installed separately, because the right build depends on the machine. (Milestone 4 added a second script that imports PyTorch, `fraudnet.score_torch`, which scores a trained PyTorch model. Note added on 2027-01-01.)
2. **Parity is checked on whole training runs, with the two real training loops.** The PyTorch model starts from the engine's weights, receives the same batches in the same order, and uses the same optimiser settings, in 64-bit on the processor. Each epoch's training loss, validation loss and average precision are then compared, and so are the final weights. The tests demand agreement to a relative tolerance of 1e-9, the tolerance of the milestone 1 parity tests. The agreement measured on the real data is about a million times tighter than that.
3. **The architecture and the starting weights follow the engine's scheme.** Hidden layers with ReLU, one output, He initialisation and zero biases. PyTorch's own default for a linear layer is a different scheme, so the model sets its weights itself.
4. **The optimiser is Adam with the penalty added to the gradient, as in the engine.** PyTorch's `AdamW` applies the penalty differently. Using it would change the training method as well as the implementation, and the comparison between the two would no longer be like for like.
5. **The training script works in 32-bit by default and can be asked for 64-bit.** 32-bit is PyTorch's default and what a real project uses. A 32-bit run does not reproduce a 64-bit run weight for weight, as the measurement above shows, so comparisons with the engine use `--float64`.
6. **The default device is the processor.** At this network size the graphics processor is slower, because the cost of each step is dominated by overhead and not by arithmetic. `--device cuda` remains available.
7. **Batches are made by indexing tensors that are already in memory.** A `DataLoader` fetches rows one at a time and was four times slower here. The training loop accepts any object that yields batches when iterated, and a `DataLoader` is such an object, so nothing prevents its use when the data no longer fits in memory.
8. **One random generator per run, used in the same fixed order as the engine's: the starting weights first, then each epoch's shuffle.** Dropout, when switched on, draws from PyTorch's global generator, which the script seeds with the same seed.
9. **The script writes a checkpoint after every epoch, and a run that is resumed from one must come out exactly as if it had never stopped.** The checkpoint therefore holds everything that carries over from one epoch to the next: the weights, the optimiser's running averages, the learning-rate schedule's position, the state of the random generators, the measurements so far, and the best weights seen. A test holds this to exact equality. The checkpoint also records what the run was started with: its settings, and a fingerprint of the training and validation rows. A run is continued only if both still match. The settings alone would not do, because they name the data file and say nothing of what is in it. Where the run folder and the data file are located is not compared, so a run can be moved and still be resumed.
10. **Saved files hold only tensors and plain Python values.** PyTorch's loader can then run in its restricted mode (`weights_only=True`, the default since PyTorch 2.6), which builds tensors and plain values and does not execute code found in a file. The two loaders ask for that mode by name and do not rely on its being the default.
11. **What the two training scripts have in common lives in one module.** The shared command-line flags, the class-weight setting and the layout of `metrics.json` are written once, in `runs.py`, so the two scripts differ only where the implementations differ. So is the order in which a finished run writes its folder: an earlier run's `metrics.json` is removed, then the model file is replaced, then the new summary is written. The summary in a run folder then either describes the model beside it or is absent, and a run that fails while training leaves an earlier model and its summary as they were. One gap is accepted: the summary is written directly, so a failure during that one write could leave a cut-off file. Such a file does not open as a summary and cannot be mistaken for one.
12. **Two small pieces are left as exercises for the repository author**, as in the earlier milestones: the forward pass of a dropout layer, and a learning-rate schedule. Both are switched off by default.

## Consequences

- "NumPy is the only runtime dependency" now holds for the engine, the data code and the engine's training script, and no longer for the repository as a whole.
- There are two training loops to keep in agreement. The parity check carries that cost, and it would fail if either loop changed what it computes.
- At this size PyTorch brings no speed. What it brings here is a second, independent implementation to compare against, and tooling the engine does not have: checkpoints, devices, a choice of precision, and layers that behave differently in training and in evaluation.
- A run on the graphics processor, or in 32-bit, is repeatable from its seed but is not expected to match a 64-bit processor run digit for digit.
- Resuming requires the settings of the interrupted run and the rows it was trained on. The script refuses to resume with others. The number of epochs is one of those settings, so a finished run cannot be extended by resuming it; it has to be run again.
- A checkpoint is tied to the prepared data, not to the file it came from. A change to the preprocessing therefore makes older checkpoints unusable, which is intended: continuing such a run would mix two versions of the features.

Left out on purpose:

| Not included | Reason |
|---|---|
| `AdamW`, and other optimisers | See decision 4. A candidate for a later comparison, not for the parity milestone. |
| Mixed precision and compiled models | They speed up large networks on a graphics processor. This network is small and runs on the processor. |
| `DataLoader` worker processes | The data fits in memory; see decision 7. |
| A hyperparameter search | Milestone 2 chose the settings on the validation part. Searching further on 96 validation frauds would mostly fit noise. |
| An experiment-tracking service | Each run already writes its settings and measurements to `metrics.json`. |
