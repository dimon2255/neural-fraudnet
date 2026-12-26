# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

`fraudnet`: card fraud detection with a neural network built twice, once from scratch in NumPy (`fraudnet.engine`) and once in PyTorch (milestone 3, not built yet). It is a learning project. The author writes parts of it by hand and reads the code to understand it, so clarity matters more than cleverness.

Two commitments from [ADR 001](docs/adr/001-build-the-network-twice.md) shape every change:

- The engine's correctness rests on tests (numerical gradients and PyTorch parity), not on inspection.
- Results are reported as they come out, including when the network loses to a simpler model. The first real result is that the network ranks frauds no better than a single linear layer; the docs say so plainly.

Milestones: 1 engine (done), 2 real data and first training (done), 3 PyTorch model (next), 4 evaluation with the held-back test set, 5 packaging. The README has the roadmap; `docs/PROGRESS-m<N>-<slug>.md` has each milestone's state.

## Commands

Assumes the virtual environment is active. Otherwise call its interpreter directly: `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere.

```bash
pip install -e ".[dev]"        # numpy, pytest, ruff. PyTorch is installed separately; see the README

python -m pytest -q                                                  # everything, about 10 seconds
python -m pytest tests/test_metrics.py::test_a_hand_worked_ranking   # one test
python -m pytest tests/data -k scaler                                # by keyword
python -m pytest tests/test_exercises_3_and_4.py -v                  # one milestone's exercises (an unwritten one shows as xfail)

ruff check                     # lint
ruff format --check            # formatting; line length is 100

python -m fraudnet.data.creditcard     # download the dataset (151 MB) to data/ and verify its SHA-256
python -m fraudnet.train_engine        # train on it, about 5 seconds; writes runs/engine/metrics.json and model.npz
python -m fraudnet.train_engine --hidden --run-dir runs/linear   # the linear control: no hidden layer
```

`train_engine` flags: `--seed`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--pos-weight` (a number or `balanced`), `--hidden` (layer sizes), `--run-dir`, and the two exercise switches `--time-of-day` and `--patience`.

## Architecture

Three groups of modules under `src/fraudnet/`, with one rule about who may import whom: **the engine knows nothing about the data, and the data code knows nothing about the engine.** Only `training.py` and `train_engine.py` import both.

**`engine/` (milestone 1): a NumPy-only autograd engine.** Design is in [ADR 002](docs/adr/002-engine-design.md) and drawn in `docs/diagrams/engine.md`.

- A `Tensor` wraps one array. Each operation builds its result through `Tensor._result(data, parents, op, backward)`, recording a closure that receives the output gradient and hands each parent its share via `_accumulate`. `Tensor.backward()` sorts the graph and runs those closures in reverse.
- Only add, multiply, power and matrix multiply carry gradient code. Negation, subtraction and division are written in terms of them. Broadcasting is undone in the backward pass by summing (`_unbroadcast`).
- `bce_with_logits` is a single operation with its own closed-form gradient, for numerical stability. It takes a `pos_weight` and raises if logits and targets differ in shape.
- Everything is float64. Layers take a `numpy.random.Generator`; nothing reads global random state.
- `Linear.weight` has shape `(in_features, out_features)`, the transpose of PyTorch's layout. Code that moves weights between the two must transpose.
- There is no no-grad mode. Leaf gradients accumulate across `backward()` calls, hence `zero_grad()`. A tensor's data must not change between the forward and backward pass.

**`data/` (milestone 2): from a file to arrays.** Decisions are in [ADR 003](docs/adr/003-dataset.md); the flow is drawn in `docs/diagrams/data-pipeline.md`.

`creditcard.py` (download, checksum, load into a `Transactions` of four arrays) → `preprocess.py` (`build_features`: 28 components and log(1 + amount); `Standardizer`) → `split.py` (`split_by_time`) → `pipeline.prepare()` (runs those in the one safe order and returns train, validation and test `Part`s) → `batches.py`.

**Glue.** `training.py` holds the epoch loop (`train_one_epoch`, `evaluate`, `fit`), `metrics.py` holds average precision and confusion counts, and `train_engine.py` is the command-line script that writes a run's `metrics.json` and `model.npz`.

## Rules the code and tests enforce

Each of these has a test that fails if it is broken. Keep them true.

- **Nothing from later rows reaches training.** `prepare()` builds row-wise features, splits, and only then fits the scaler, on the training part alone. The split is made on time values at two fixed constants (`VALIDATION_FROM`, `TEST_FROM`: hours 24 and 36), never by row position or at random.
- **The test part is held back until milestone 4.** Do not fit on it, score it, or use it for any choice. `train_engine` reads only its row count. Every figure reported so far is a validation figure and must be labelled as one.
- **The dataset is never committed.** `download()` accepts a file only if its SHA-256 matches. `/data/` and `/runs/` are git-ignored with a leading slash on purpose: an unanchored `data/` would also hide the `fraudnet.data` package from git and from ruff.
- **A seed reproduces a run exactly.** One generator per run, consumed in a fixed order: the starting weights first, then each epoch's shuffle.
- **`metrics.json` describes the model saved beside it.** With `--patience` that is the best validation epoch (the first on a tie); without it, the last epoch.
- **NumPy is the only runtime dependency.** PyTorch appears only in tests, as the reference the engine is compared with.

## Exercises: leave them unwritten

Each milestone deliberately leaves two small functions for the repository's author to write. They are stubs that raise `NotImplementedError`, with a docstring that starts `EXERCISE N`, and their tests carry an `xfail` marker.

- Do not implement an exercise, and do not treat its `NotImplementedError` or its `xfail` tests as defects.
- When asked for help with one, give a hint or point at the bug. Do not write the solution.
- Exercises are switched off by default (a flag such as `--patience`), so nothing else depends on them. The code around each one is written and tested separately; for example, the tests of `fit` replace `should_stop` with a stand-in.
- When the author finishes one, its tests report `XPASS`: remove the marker, and update the Open items table in that milestone's progress record.

The open exercises are listed under Open items in the newest `docs/PROGRESS-m<N>-*.md`. At the time of writing none is open. The four so far are written and their tests run as ordinary tests: `Tensor.tanh` and the momentum branch of `SGD.step` (milestone 1, `tests/engine/test_exercises.py`), then `time_of_day_features` in `data/preprocess.py` and `should_stop` in `training.py` (milestone 2, `tests/test_exercises_3_and_4.py`). The next two come with milestone 3.

## Tests

- **No test may need the real dataset or the network.** `tests/conftest.py` provides `make_transactions`, `write_csv` and `csv_file`, which build a small file in the real format. Downloads are tested with `file://` URLs and a scripted replacement for `_fetch`.
- `tests/data/test_real_file.py` checks the facts stated in ADR 003 against the real file and is skipped when `data/creditcard.csv` is absent. `tests/engine/test_torch_parity.py` is skipped when PyTorch is not installed.
- The test folders have no `__init__.py`, so **every test file name must be unique across folders**. Two files with the same name break collection.
- A new `Tensor` operation needs an entry in `CASES` in `tests/engine/test_ops_gradcheck.py`, which checks its forward value against plain NumPy and its backward function against a numerical gradient.
- Write tests that would fail against a plausibly broken implementation. Reviews of both milestones found tests that passed against planted bugs, such as an assertion that read back a constant the code had just written. Prefer recomputing the expected value independently, for example from the reloaded model.

## Documentation

Non-trivial work keeps `docs/` current, and the docs are part of the deliverable:

- `docs/adr/NNN-slug.md`: one decision each (Status, Context, Decision, Consequences).
- `docs/PROGRESS-m<N>-<slug>.md`: one per milestone, with status, results, evidence (the commands run, what the passing tests establish and what they do not), the independent review and its fixes, decisions made on the way, and open items.
- `docs/diagrams/*.md`: Mermaid diagrams.

Conventions in prose and docstrings: plain language a newcomer can follow, with docstrings that explain why and not only what. Prose uses British spelling (optimiser, standardise) while code identifiers follow PyTorch's names (`Optimizer`, `Standardizer`). State only what was measured, say what was not checked, and keep verified facts apart from ones read from a secondary source.
