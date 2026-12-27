# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

`fraudnet`: card fraud detection with a neural network built twice, once from scratch in NumPy (`fraudnet.engine`) and once in PyTorch (`fraudnet.pytorch`). It is a learning project. The author writes parts of it by hand and reads the code to understand it, so clarity matters more than cleverness.

Two commitments from [ADR 001](docs/adr/001-build-the-network-twice.md) shape every change:

- The engine's correctness rests on tests (numerical gradients and PyTorch parity), not on inspection. Since milestone 3 that includes whole training runs: the two implementations are trained side by side and must agree.
- Results are reported as they come out, including when the network loses to a simpler model, or when the framework turns out slower than the from-scratch code. The docs say such things plainly.

Milestones: 1 engine (done), 2 real data and first training (done), 3 PyTorch model (done), 4 evaluation with the held-back test set (next), 5 packaging. The README has the roadmap; `docs/PROGRESS-m<N>-<slug>.md` has each milestone's state.

## Commands

Assumes the virtual environment is active. Otherwise call its interpreter directly: `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere.

```bash
pip install -e ".[dev]"        # numpy, pytest, ruff. PyTorch is installed separately; see the README

python -m pytest -q                                                  # everything, about 40 seconds
python -m pytest tests/test_metrics.py::test_a_hand_worked_ranking   # one test
python -m pytest tests/data -k scaler                                # by keyword
python -m pytest tests/pytorch                                       # the PyTorch side only
python -m pytest tests/pytorch/test_exercises_5_and_6.py -v          # one milestone's exercises (an unwritten one shows as xfail)

ruff check                     # lint
ruff format --check            # formatting; line length is 100

python -m fraudnet.data.creditcard     # download the dataset (151 MB) to data/ and verify its SHA-256
python -m fraudnet.train_engine        # train the from-scratch network; writes runs/engine/metrics.json and model.npz
python -m fraudnet.train_engine --hidden --run-dir runs/linear   # the linear control: no hidden layer
python -m fraudnet.train_torch         # train the PyTorch network; writes runs/torch/metrics.json, model.pt and checkpoint.pt
python -m fraudnet.train_torch --resume                          # continue an interrupted run, with otherwise the same flags
python -m fraudnet.pytorch.parity      # train both from the same weights and batches, and print how far apart they end
```

Both training scripts take `--seed`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--pos-weight` (a number or `balanced`), `--hidden` (layer sizes), `--run-dir`, `--time-of-day` and `--patience`. `train_torch` adds `--device` (`cpu` or `cuda`), `--float64`, `--resume`, and the two exercise switches `--dropout` and `--schedule`. `parity` takes the shared flags.

## Architecture

Four groups of modules under `src/fraudnet/`, with two rules about who may import whom. `tests/test_import_rules.py` holds both, and `docs/diagrams/pytorch-training.md` draws the dependencies.

- **The engine knows nothing about the data, and the data code knows nothing about the engine.** They meet only in the glue modules.
- **PyTorch is imported only under `pytorch/` and by `train_torch.py`.** Nothing else may import PyTorch, or import those modules. The engine, the data code and `train_engine.py` run without PyTorch installed.

**`engine/` (milestone 1): a NumPy-only autograd engine.** Design is in [ADR 002](docs/adr/002-engine-design.md) and drawn in `docs/diagrams/engine.md`.

- A `Tensor` wraps one array. Each operation builds its result through `Tensor._result(data, parents, op, backward)`, recording a closure that receives the output gradient and hands each parent its share via `_accumulate`. `Tensor.backward()` sorts the graph and runs those closures in reverse.
- Only add, multiply, power and matrix multiply carry gradient code. Negation, subtraction and division are written in terms of them. Broadcasting is undone in the backward pass by summing (`_unbroadcast`).
- `bce_with_logits` is a single operation with its own closed-form gradient, for numerical stability. It takes a `pos_weight` and raises if logits and targets differ in shape.
- Everything is float64. Layers take a `numpy.random.Generator`; nothing reads global random state.
- `Linear.weight` has shape `(in_features, out_features)`, the transpose of PyTorch's layout. Code that moves weights between the two must transpose.
- There is no no-grad mode. Leaf gradients accumulate across `backward()` calls, hence `zero_grad()`. A tensor's data must not change between the forward and backward pass.

**`data/` (milestone 2): from a file to arrays.** Decisions are in [ADR 003](docs/adr/003-dataset.md); the flow is drawn in `docs/diagrams/data-pipeline.md`.

`creditcard.py` (download, checksum, load into a `Transactions` of four arrays) → `preprocess.py` (`build_features`: 28 components and log(1 + amount); `Standardizer`) → `split.py` (`split_by_time`) → `pipeline.prepare()` (runs those in the one safe order and returns train, validation and test `Part`s) → `batches.py`.

**`pytorch/` (milestone 3): the same network in PyTorch.** Decisions are in [ADR 004](docs/adr/004-pytorch-model.md).

- `model.py`: `TorchMLP` has the engine's architecture and its starting scheme (He weights, zero biases), set from a `torch.Generator`. `copy_engine_weights` starts a PyTorch model from an engine model's weights and transposes each one.
- `training.py` mirrors the engine's loop: `train_one_epoch`, `evaluate`, `fit`. Each function sets the mode it needs (`model.train()` or `model.eval()`), and scoring runs under `torch.no_grad()`. `fit` takes any iterable of batches (`ShuffledBatches`, or a `DataLoader`), continues from a `Progress`, and uses the engine side's `should_stop` and `EpochResult`. `make_optimizer` is the one place the optimiser is chosen: Adam with the penalty added to the gradient, as in the engine, not `AdamW`.
- `saving.py` writes `model.pt` (weights, architecture, scaler) and `checkpoint.pt` (everything a run needs to continue). Both hold only tensors and plain values, so `torch.load` stays in its restricted mode, which both loaders ask for by name (`weights_only=True`). A NumPy number in a checkpoint is enough to make it unreadable.
- `parity.py` trains the engine's network and the PyTorch one from the same weights on the same batches, each with its own `fit`, in 64-bit, and reports the differences.
- `schedule.py` builds learning-rate schedules that move once per update.

**Glue.** `training.py` holds the engine's epoch loop (`train_one_epoch`, `evaluate`, `fit`) and the stopping rule. `metrics.py` holds average precision and confusion counts. `runs.py` holds what the two training scripts share: the common flags, the class-weight setting, and the summary written to `metrics.json`. `train_engine.py` and `train_torch.py` are the two scripts; they differ only where the implementations differ.

## Rules the code and tests enforce

Each of these has a test that fails if it is broken. Keep them true.

- **Nothing from later rows reaches training.** `prepare()` builds row-wise features, splits, and only then fits the scaler, on the training part alone. The split is made on time values at two fixed constants (`VALIDATION_FROM`, `TEST_FROM`: hours 24 and 36), never by row position or at random.
- **The test part is held back until milestone 4.** Do not fit on it, score it, or use it for any choice. The training scripts read only its row count. Every figure reported so far is a validation figure and must be labelled as one.
- **The dataset is never committed.** `download()` accepts a file only if its SHA-256 matches. `/data/` and `/runs/` are git-ignored with a leading slash on purpose: an unanchored `data/` would also hide the `fraudnet.data` package from git and from ruff.
- **A seed reproduces a run exactly.** One generator per run, consumed in a fixed order: the starting weights first, then each epoch's shuffle. That holds for both scripts: a NumPy generator in `train_engine`, a `torch.Generator` in `train_torch`. Dropout draws from PyTorch's global generator, which `train_torch` seeds from the same seed.
- **`metrics.json` describes the model saved beside it.** With `--patience` that is the best validation epoch (the first on a tie); without it, the last epoch. The two scripts write the same layout, and in the same order once training has finished: `remove_summary` (the earlier run's summary goes), then the model file, then `write_summary`. Keep those three calls together and in that order. A run that fails while saving leaves no summary; one that fails while training leaves the earlier model and its summary as they were.
- **The two implementations train the same network.** Started from the same weights and given the same batches, the engine's `fit` and PyTorch's `fit` must agree in every epoch's measurements and in the final weights, to a relative tolerance of 1e-9. A change to either loop that alters what it computes fails `tests/pytorch/test_training_parity.py`.
- **A resumed run is the run that never stopped.** `train_torch --resume` must reproduce an uninterrupted run exactly, so anything new that carries over between epochs has to go into the checkpoint. A checkpoint is refused if any setting that decides what the run computes differs, or if the training or validation rows do (the checkpoint holds a fingerprint of them). A new flag of `train_torch` is compared automatically; add it to the parametrised refusal test in `tests/pytorch/test_train_torch.py`.
- **NumPy is the only runtime dependency of the engine, the data code and `train_engine`.** PyTorch is needed only by `fraudnet.pytorch` and `train_torch`, is not in `pyproject.toml`, and is installed separately.

## Exercises: leave them unwritten

Each milestone deliberately leaves two small functions for the repository's author to write. They are stubs that raise `NotImplementedError`, with a docstring that starts `EXERCISE N`, and their tests carry an `xfail` marker.

- Do not implement an exercise, and do not treat its `NotImplementedError` or its `xfail` tests as defects.
- When asked for help with one, give a hint or point at the bug. Do not write the solution.
- Exercises are switched off by default (a flag such as `--dropout`), so nothing else depends on them. The code around each one is written and tested separately with a stand-in; for example, the tests of the PyTorch script replace `Dropout` with `torch.nn.Dropout`.
- When the author finishes one, its tests report `XPASS`: remove the marker, and update the Open items table in that milestone's progress record.

The open exercises are listed under Open items in the newest `docs/PROGRESS-m<N>-*.md`. At the time of writing one is open: `warmup_cosine` in `pytorch/schedule.py` (exercise 6, milestone 3), tested in `tests/pytorch/test_exercises_5_and_6.py`. The five earlier ones are written and their tests run as ordinary tests: `Tensor.tanh` and the momentum branch of `SGD.step` (milestone 1), `time_of_day_features` and `should_stop` (milestone 2), and `Dropout.forward` in `pytorch/model.py` (exercise 5, milestone 3). The script tests that were written with a stand-in for an exercise keep it after the exercise is done, so they go on testing the code around it on its own.

## Tests

- **No test may need the real dataset or the network.** `tests/conftest.py` provides `make_transactions`, `write_csv` and `csv_file`, which build a small file in the real format. Downloads are tested with `file://` URLs and a scripted replacement for `_fetch`.
- `tests/data/test_real_file.py` checks the facts stated in ADR 003 against the real file and is skipped when `data/creditcard.csv` is absent, as is the one real-file test in `tests/pytorch/test_training_parity.py`.
- Everything under `tests/pytorch/`, and `tests/engine/test_torch_parity.py`, is skipped when PyTorch is not installed. Each of those files calls `pytest.importorskip("torch")` before it imports code that needs PyTorch, which is why ruff's rule E402 is switched off for `tests/pytorch/` in `pyproject.toml`. Tests that need a graphics processor skip themselves without one.
- **CI runs the suite twice** (`.github/workflows/ci.yml`, on every pull request and every push to `main`): once with only what `pyproject.toml` lists, together with `ruff check` and `ruff format --check`, and once with the CPU build of PyTorch added. The runners have neither the dataset nor a graphics processor, so the tests that need one are skipped there and run only on a machine that has it.
- The test folders have no `__init__.py`, so **every test file name must be unique across folders**. Two files with the same name break collection.
- A new `Tensor` operation needs an entry in `CASES` in `tests/engine/test_ops_gradcheck.py`, which checks its forward value against plain NumPy and its backward function against a numerical gradient.
- Write tests that would fail against a plausibly broken implementation. Reviews of both milestones found tests that passed against planted bugs, such as an assertion that read back a constant the code had just written. Prefer recomputing the expected value independently, for example from the reloaded model.

## Documentation

Non-trivial work keeps `docs/` current, and the docs are part of the deliverable:

- `docs/adr/NNN-slug.md`: one decision each (Status, Context, Decision, Consequences).
- `docs/PROGRESS-m<N>-<slug>.md`: one per milestone, with status, results, evidence (the commands run, what the passing tests establish and what they do not), the independent review and its fixes, decisions made on the way, and open items.
- `docs/diagrams/*.md`: Mermaid diagrams.

Conventions in prose and docstrings: plain language a newcomer can follow, with docstrings that explain why and not only what. Prose uses British spelling (optimiser, standardise) while code identifiers follow PyTorch's names (`Optimizer`, `Standardizer`). State only what was measured, say what was not checked, and keep verified facts apart from ones read from a secondary source.
