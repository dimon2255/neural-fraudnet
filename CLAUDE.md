# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repository is

`fraudnet`: card fraud detection with a neural network built twice, once from scratch in NumPy (`fraudnet.engine`) and once in PyTorch (`fraudnet.pytorch`). It is a learning project. The author writes parts of it by hand and reads the code to understand it, so clarity matters more than cleverness.

Two commitments from [ADR 001](docs/adr/001-build-the-network-twice.md) shape every change:

- The engine's correctness rests on tests (numerical gradients and PyTorch parity), not on inspection. Since milestone 3 that includes whole training runs: the two implementations are trained side by side and must agree.
- Results are reported as they come out, including when the network loses to a simpler model, or when the framework turns out slower than the from-scratch code. The docs say such things plainly.

Milestones: 1 engine (done), 2 real data and first training (done), 3 PyTorch model (done), 4 evaluation (done: measured on the validation part, and once on the held-back test part on 2026-12-29), 5 packaging (built on 2026-12-29: a scoring API and a model card; both of its exercises are written), 6 release (done on 2027-01-01: an MIT licence, a cleanup, an example that trains one epoch at a time and asks the API after each, a validation from a fresh clone, and the repository made public by its author). The README has the roadmap; `docs/PROGRESS-m<N>-<slug>.md` has each milestone's state.

**The repository is public since 2027-01-01.** Whatever is pushed is published, and cannot be taken back: `main` refuses a force push and a deletion, for everyone. Before a push, read what is in it for names, paths and addresses that are not this project's. GitHub refuses a push that holds a secret it recognises, and a workflow may use only GitHub's own actions. The settings, and how each was checked, are in the milestone 6 record.

## Commands

Python 3.11 or newer. Assumes the virtual environment is active. Otherwise call its interpreter directly: `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere.

```bash
pip install -e ".[dev]"        # numpy, pytest, ruff. PyTorch is installed separately; see the README
pip install -e ".[trees]"      # scikit-learn, for the tree baseline and as a reference in the tests
pip install -e ".[api]"        # FastAPI, uvicorn and httpx2, for the scoring API, its tests and the example

python -m pytest -q                                                  # everything, one to three minutes
python -m pytest tests/test_metrics.py::test_a_hand_worked_ranking   # one test
python -m pytest tests/data -k scaler                                # by keyword
python -m pytest tests/pytorch                                       # the PyTorch side only
python -m pytest tests/test_exercises_9_and_10.py -v                 # one milestone's exercises (an unwritten one shows as xfail)

ruff check                     # lint
ruff format --check            # formatting; line length is 100

python -m fraudnet.data.creditcard     # download the dataset (151 MB) to data/ and verify its SHA-256
python -m fraudnet.train_engine        # train the from-scratch network; writes runs/engine/metrics.json and model.npz
python -m fraudnet.train_engine --hidden --run-dir runs/linear   # the linear control: no hidden layer
python -m fraudnet.train_torch         # train the PyTorch network; writes runs/torch/metrics.json, model.pt and checkpoint.pt
python -m fraudnet.train_torch --resume                          # continue an interrupted run, with otherwise the same flags
python -m fraudnet.pytorch.parity      # train both from the same weights and batches, and print how far apart they end
python -m fraudnet.train_trees         # train the tree baseline (scikit-learn); writes runs/trees/metrics.json and model.pkl
python -m fraudnet.score_engine        # score the validation part with a run's model; writes scores-validation.npz
python -m fraudnet.score_torch         # the same for a PyTorch run, and score_trees for the tree baseline
python -m fraudnet.evaluate runs/engine runs/torch runs/trees   # measure scored runs; writes evaluation.json to each
python -m fraudnet.serve               # serve an evaluated engine run on http://127.0.0.1:8000; /docs describes the API
python examples/watch_it_learn.py      # train one epoch at a time and ask the API after each; writes runs/watch/epoch-NN
```

Both training scripts take `--seed`, `--epochs`, `--batch-size`, `--lr`, `--weight-decay`, `--pos-weight` (a number or `balanced`), `--hidden` (layer sizes), `--run-dir`, `--time-of-day` and `--patience`. `train_torch` adds `--device` (`cpu` or `cuda`), `--float64`, `--resume`, and the two exercise switches `--dropout` and `--schedule`. `parity` takes the shared flags. `train_trees` takes `--trees`, `--learning-rate`, `--leaves`, `--l2` and `--min-leaf-rows`, and has no seed because nothing in it is random. The three scoring scripts take `--run-dir`, `--part` and `--data`. `evaluate` takes run folders, the two assumed costs (`--false-alarm-cost`, `--missed-fraud-fee`), `--baseline`, the two exercise switches `--roc-auc` and `--bootstrap` (with `--seed`), and `--test`, which takes no other flag. `serve` takes `--run-dir`, `--host`, `--port`, and the two exercise switches `--explain` and `--drift`. `examples/watch_it_learn.py` takes the shared training flags and refuses `--patience`.

## Architecture

Six groups of modules under `src/fraudnet/`, with five rules about who may import whom. `tests/test_import_rules.py` holds them, and `docs/diagrams/pytorch-training.md`, `docs/diagrams/evaluation.md` and `docs/diagrams/serving.md` draw the dependencies and the flow.

- **The engine knows nothing about the data, and the data code knows nothing about the engine.** They meet only in the glue modules.
- **PyTorch is imported only under `pytorch/` and by `train_torch.py` and `score_torch.py`.** Nothing else may import PyTorch, or import those modules. The engine, the data code and `train_engine.py` run without PyTorch installed.
- **scikit-learn is imported only by `train_trees.py` and `score_trees.py`.** It is an optional extra (`trees`) in `pyproject.toml`.
- **The evaluation code knows scores and nothing else.** Inside the project, `evaluation/` imports only its own modules and `fraudnet.metrics`. It runs with NumPy alone, and so do `scoring.py`, `score_engine.py` and `evaluate.py`.
- **The web framework is imported only by `serve.py`, and nothing imports `serve.py`.** FastAPI, pydantic and uvicorn are an optional extra (`api`) in `pyproject.toml`. The scoring behind the API (`serving.py`, `explain.py`, `monitoring.py`) runs with NumPy alone, and the whole service loads neither PyTorch nor scikit-learn.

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

**`evaluation/` (milestone 4): measuring a model from its scores.** Decisions are in [ADR 005](docs/adr/005-evaluation.md); the flow is drawn in `docs/diagrams/evaluation.md`.

- Evaluation works on files of scores, in three steps: train (a model file), score (`scores-validation.npz`: one logit per row, with the row's label and amount), evaluate (`evaluation.json`). The evaluation never opens a model, so all three kinds of model are measured by the same code.
- `curves.py` (the precision-recall curve), `calibration.py` (`log_loss`, the reliability table with fixed unequal bands, and `PlattScaling`, a two-number correction fitted by Newton's method), `cost.py` (`cost_of` a decision under two assumed prices, `cheapest_cut`, and `expected_cost_rule`, which flags when probability × (amount + fee) exceeds (1 − probability) × false-alarm cost), `scores.py` (the scores file), `bootstrap.py` (exercise 8).
- `report.py` keeps two things apart: `choose` fits the calibration and finds the cheapest cut, and refuses any part but validation; `measure` reports on scores with given choices and fits nothing.
- A score is always a logit. The network's raw output and the tree model's `decision_function` are both on that scale.

**Serving (milestone 5): one raw transaction in, a score and two decisions out.** Decisions are in [ADR 006](docs/adr/006-scoring-api.md); the flow is drawn in `docs/diagrams/serving.md`.

- `serving.py` holds `Scorer`. `Scorer.from_run` opens the folder of an engine run that has been scored and evaluated: the model, the scaler saved with it, and the choices in `evaluation.json`. `Scorer.score` takes raw values (the 28 components, the amount, the time if the model was trained with it) and returns logits, corrected probabilities and both decisions.
- It has no step of its own. A request goes through `build_features`, the saved `Standardizer`, the function `score_engine` scores with, the `PlattScaling` of the choices and `expected_cost_rule`: the code training and the evaluation use. Do not add a second version of any of them here.
- `serve.py` is the web layer and nothing else: pydantic models that check a request (strict types, no unknown fields, exactly 28 finite components, 1 to 1,000 transactions), four addresses (`/health`, `/model`, `/score`, `/drift`), and the script. Its handlers are plain functions, so requests run on worker threads.
- The API answers with both decisions that milestone 4 measured, the frozen cut and the expected-cost rule, and has no default between them: one chosen now would be chosen with the test figures in view.
- `explain.py` (exercise 9, behind `--explain`) and `monitoring.py` (exercise 10 and `ScoreMonitor`, behind `--drift`). With a switch on and its exercise unwritten, the API answers 501 for that feature and goes on scoring.
- `MODEL_CARD.md` at the top of the repository describes the served model. Its figures come from the milestone 4 progress record and from the saved evaluation files of one run, each labelled with its part.

**`examples/` (milestone 6): outside the package.** Decisions are in [ADR 007](docs/adr/007-release.md).

- `examples/watch_it_learn.py` calls `train_one_epoch` in a loop of its own. After every epoch it saves the network as a run (`runs/watch/epoch-NN`), scores the validation part, evaluates it, opens the run as the service does and asks the web layer about three validation transactions, picked by amount: the smallest fraud, the largest fraud and the largest genuine payment, the first in the file where amounts are equal.
- It is not under `src/fraudnet/` because it imports `serve.py`, which nothing in the package may do. It asks the API through FastAPI's test client, inside its own process.
- It has no step of its own. It calls `save_model`, `summarise`, `score_engine.main`, `evaluate_validation` and `Scorer.from_run`, the functions the scripts call.
- With the default seed, on a machine whose log lists the seed 0 model of milestone 4, the project stops the example at epoch 20: that epoch's model file is that model, byte for byte, and its choices are frozen. The refusal is right. Use another seed; never work around it.

**Glue.** `training.py` holds the engine's epoch loop (`train_one_epoch`, `evaluate`, `fit`) and the stopping rule. `metrics.py` holds average precision, confusion counts and `roc_auc` (exercise 7). `runs.py` holds what the training scripts share: the common flags, the class-weight setting, and the summary written to `metrics.json`. `train_engine.py` and `train_torch.py` are the two network scripts; they differ only where the implementations differ. `train_trees.py` trains the tree baseline, scikit-learn's `HistGradientBoostingClassifier` with early stopping off and `l2_regularization=1` (without that penalty the model breaks down on this data). `scoring.py` holds what the three scoring scripts share, including the guard on the test part; `score_engine.py`, `score_torch.py` and `score_trees.py` each add only how their kind of model is opened. `evaluate.py` is the script that turns scores into `evaluation.json` and a printed report.

## Rules the code and tests enforce

Each of these has a test that fails if it is broken. Keep them true.

- **Nothing from later rows reaches training.** `prepare()` builds row-wise features, splits, and only then fits the scaler, on the training part alone. The split is made on time values at two fixed constants (`VALIDATION_FROM`, `TEST_FROM`: hours 24 and 36), never by row position or at random.
- **The test part was opened once, by the repository's author, on 2026-12-29, and is not scored again.** The sixteen models of ADR 005 were each scored on it one time, and the milestone 4 progress record holds the result and a copy of the log. Never run a scoring script with `--part test` on a run trained on the real file, and never index `data.test` of it: a further scoring is a further opening, which the log counts and the record that reports it has to say. No model, setting or cut is changed in response to a test figure. Tests and experiments use the small files from `tests/conftest.py`, where the test part is free to use. The training scripts read only its row count. Every figure is labelled with the part it was measured on: the test figures are those under "The one measurement on the test part" in the progress record, and every other figure reported so far is a validation figure.
- **Test rows are read in one place, after the choices are frozen, and every reading is logged.** That place is `scoring.score` when asked for `--part test`. It refuses unless `evaluation.json` exists for exactly this model, and unless the dataset path is the one the run recorded when it was trained (a run has one log). It then adds a line to `<dataset file>.test-openings.jsonl`, and only then reads the rows. Scoring one part never reads the other.
- **Nothing is chosen on the test part.** `choose` accepts validation scores only. `measure` fits nothing. `evaluate --test` takes every setting and choice from `evaluation.json` and refuses any other flag. Once a model's test part has been scored, its `evaluation.json` is no longer written, in any folder: `evaluate` refuses when the run folder holds test scores of the model or the log lists its hash. It also refuses a run whose dataset file is not found at the recorded path, because a log that cannot be found must not read as "never scored"; with the default relative path that means running the commands from the repository root.
- **Every file in a run folder names its model.** Scores and evaluations carry the SHA-256 of the model file. A file whose hash is not that of the model now in the folder is refused, never reported.
- **The dataset is never committed.** `download()` accepts a file only if its SHA-256 matches. `/data/` and `/runs/` are git-ignored with a leading slash on purpose: an unanchored `data/` would also hide the `fraudnet.data` package from git and from ruff.
- **A seed reproduces a run exactly.** One generator per run, consumed in a fixed order: the starting weights first, then each epoch's shuffle. That holds for both scripts: a NumPy generator in `train_engine`, a `torch.Generator` in `train_torch`. Dropout draws from PyTorch's global generator, which `train_torch` seeds from the same seed.
- **`metrics.json` describes the model saved beside it.** With `--patience` that is the best validation epoch (the first on a tie); without it, the last epoch. The two scripts write the same layout, and in the same order once training has finished: `remove_summary` (the earlier run's summary goes), then the model file, then `write_summary`. `train_trees` writes its folder in the same order. Keep those three calls together and in that order. A run that fails while saving leaves no summary; one that fails while training leaves the earlier model and its summary as they were.
- **The two implementations train the same network.** Started from the same weights and given the same batches, the engine's `fit` and PyTorch's `fit` must agree in every epoch's measurements and in the final weights, to a relative tolerance of 1e-9. A change to either loop that alters what it computes fails `tests/pytorch/test_training_parity.py`.
- **A resumed run is the run that never stopped.** `train_torch --resume` must reproduce an uninterrupted run exactly, so anything new that carries over between epochs has to go into the checkpoint. A checkpoint is refused if any setting that decides what the run computes differs, or if the training or validation rows do (the checkpoint holds a fingerprint of them). A new flag of `train_torch` is compared automatically; add it to the parametrised refusal test in `tests/pytorch/test_train_torch.py`.
- **NumPy is the only runtime dependency of the engine, the data code, `train_engine`, the whole evaluation and the scoring core of the service.** PyTorch is needed only by `fraudnet.pytorch`, `train_torch` and `score_torch`, is not in `pyproject.toml`, and is installed separately. scikit-learn is needed only by `train_trees` and `score_trees`. FastAPI is needed only by `serve`.
- **Serving gives the answers that were measured.** The scores `Scorer` gives for the validation rows must equal the scores file the evaluation read, to a relative tolerance of 1e-9, and its decisions must add up to the counts in `evaluation.json`. The same holds through the web layer. A change to how features are built or scaled that reaches training and not serving, or the other way round, fails `tests/test_serving.py`.
- **A transaction scores, and is decided, the same alone as among others.** Nothing is computed across the rows of a request, and the scaler is never fitted when serving. The single cut allows for rounding: the cut is the exact score of one validation row, which can come out a unit lower in the last digit in a batch of another size, so a score within a relative 1e-9 below the cut counts as reaching it (`_CUT_TOLERANCE` in `serving.py`). Do not replace that with a plain `>=`. The evaluation code keeps its plain comparison and is not to be changed for this.
- **A run is served only with an evaluation written for exactly its model.** `Scorer.from_run` compares the SHA-256 of the model file with the one `evaluation.json` names, and also refuses a run whose list of features is not the one the code builds now.
- **The service never reads the dataset**, so it cannot touch the test part. One test serves a run with its dataset file deleted, and another records every file that is opened while a run is opened and scored: the run's own three files and nothing else, with the dataset and the log beside it in place.
- **A request that fails the project's checks is refused with a 422 that does not repeat the value sent.** FastAPI's own refusal echoes the value, and fails while being written when the value is NaN or infinity; `serve.py` replaces it. A body that cannot be read as JSON at all (bytes that are not text, a number of thousands of digits, brackets nested without end) is answered by FastAPI itself with a 400 before those checks are reached. No bad request may end in a 500.
- **The example trains the network `train_engine` trains.** After N epochs `examples/watch_it_learn.py` must hold the weights, and write the summary, that `train_engine --epochs N` writes with the same flags, and each epoch's answers must be those of that epoch's own run. A change to one loop and not the other fails `tests/test_watch_it_learn.py`.
- **A tree model is saved with `pickle` and opened only if it is the file the run wrote.** `train_trees` records the SHA-256 of `model.pkl` in `metrics.json`, and `load_model` refuses a file that differs, before opening it.
- **The cost figures rest on two assumed numbers**, the defaults of `Costs`: 10 for a false alarm and the amount plus 20 for a missed fraud. Any figure that depends on them has to say so.

## Exercises: leave them unwritten

Each milestone deliberately leaves two small functions for the repository's author to write. Each starts as a stub that raises `NotImplementedError`, with a docstring that starts `EXERCISE N`, and tests that carry an `xfail` marker until it is written.

- Do not implement an exercise, and do not treat its `NotImplementedError` or its `xfail` tests as defects.
- When asked for help with one, give a hint or point at the bug. Do not write the solution.
- Exercises are switched off by default (a flag such as `--dropout`, `--roc-auc` or `serve --explain`), so nothing else depends on them. The code around each one is written and tested separately with a stand-in; for example, the tests of the PyTorch script replace `Dropout` with `torch.nn.Dropout`. Where no library function can stand in, the stand-in is deliberately not a solution: the report's tests replace `roc_auc` and `bootstrap_interval` with functions that only show what they were called with.
- When the author finishes one, its tests report `XPASS`: remove the marker, and update the Open items table in that milestone's progress record.

The open exercises are listed under Open items in the newest `docs/PROGRESS-m<N>-*.md`. At the time of writing none is open: all ten are written and their tests run as ordinary tests. They are `Tensor.tanh` and the momentum branch of `SGD.step` (milestone 1), `time_of_day_features` and `should_stop` (milestone 2), `Dropout.forward` in `pytorch/model.py` and `warmup_cosine` in `pytorch/schedule.py` (exercises 5 and 6, milestone 3), `roc_auc` in `metrics.py` and `bootstrap_interval` in `evaluation/bootstrap.py` (exercises 7 and 8, milestone 4, behind `evaluate --roc-auc` and `evaluate --bootstrap`), and `occlusion_contributions` in `explain.py` and `population_stability_index` in `monitoring.py` (exercises 9 and 10, milestone 5, behind `serve --explain` and `serve --drift`). The tests of the last two are in `tests/test_exercises_9_and_10.py`, and the tests of the code around them (`tests/test_serving.py`, `tests/test_monitoring.py`, `tests/test_serve.py`) use stand-ins that are not solutions. The script tests that were written with a stand-in for an exercise keep it after the exercise is done, so they go on testing the code around it on its own.

## Tests

- **No test may need the real dataset or the network.** `tests/conftest.py` provides `make_transactions`, `write_csv` and `csv_file`, which build a small file in the real format, and `seal`, which replaces one part of the prepared data with a stand-in that fails when its rows are read. Downloads are tested with `file://` URLs and a scripted replacement for `_fetch`.
- `tests/data/test_real_file.py` checks the facts stated in ADR 003 against the real file and is skipped when `data/creditcard.csv` is absent, as is the one real-file test in `tests/pytorch/test_training_parity.py`.
- Everything under `tests/pytorch/`, and `tests/engine/test_torch_parity.py`, is skipped when PyTorch is not installed. Each of those files calls `pytest.importorskip("torch")` before it imports code that needs PyTorch, which is why ruff's rule E402 is switched off for `tests/pytorch/` in `pyproject.toml`. Tests that need a graphics processor skip themselves without one. `tests/test_train_trees.py` and `tests/evaluation/test_sklearn_reference.py` are skipped when scikit-learn is not installed; they call `pytest.importorskip("sklearn")` as a bare statement, which ruff accepts ahead of imports. `tests/test_serve.py` and `tests/test_watch_it_learn.py` are skipped in the same way when FastAPI or `httpx2` (which its test client runs on) is not installed. The second loads the example from its file, because `examples/` is not a package. The tests of the scoring core, the monitor and the two exercises need neither.
- **The evaluation code is held against scikit-learn**, as the engine is held against PyTorch: where scikit-learn has the same measure, `tests/evaluation/test_sklearn_reference.py` demands agreement.
- **CI has three jobs** (`.github/workflows/ci.yml`, on every pull request and every push to `main`): one with NumPy and the `dev` extra alone, together with `ruff check` and `ruff format --check`; one with the CPU build of PyTorch and scikit-learn added; and one with the `api` extra and neither of those, so the tests of the API and of the example run and the service is shown to need neither. The first and the third run once for each Python version the project claims, 3.11 to 3.14; the second runs on 3.12 only. A version is claimed in `pyproject.toml` only while CI tries it. The runners have neither the dataset nor a graphics processor, so the tests that need one are skipped there and run only on a machine that has it.
- The test folders have no `__init__.py`, so **every test file name must be unique across folders**. Two files with the same name break collection.
- A new `Tensor` operation needs an entry in `CASES` in `tests/engine/test_ops_gradcheck.py`, which checks its forward value against plain NumPy and its backward function against a numerical gradient.
- **A test of the API that sends NaN or infinity writes the body itself** (`content=json.dumps(body)`), so the words reach the service as a caller's would.
- Write tests that would fail against a plausibly broken implementation. Reviews of every milestone found tests that passed against planted bugs, such as an assertion that read back a constant the code had just written. Prefer recomputing the expected value independently, for example from the reloaded model.

## Documentation

Non-trivial work keeps `docs/` current, and the docs are part of the deliverable:

- `docs/adr/NNN-slug.md`: one decision each (Status, Context, Decision, Consequences).
- `docs/PROGRESS-m<N>-<slug>.md`: one per milestone, with status, results, evidence (the commands run, what the passing tests establish and what they do not), the independent review and its fixes, decisions made on the way, and open items.
- `docs/diagrams/*.md`: Mermaid diagrams.
- `docs/assets/watch-it-learn.gif`: the animation at the top of the README. It is the output of one run of `examples/watch_it_learn.py --seed 5`, drawn line for line and paced to 30 seconds. It and the text block under "Fifth result" show the same run, so a change to what the example prints means a new run, a new block and a new GIF. The milestone 6 record says how it was made; the tool is not in the repository, because it needs Pillow.

Conventions in prose and docstrings: plain language a newcomer can follow, with docstrings that explain why and not only what. Prose uses British spelling (optimiser, standardise) while code identifiers follow PyTorch's names (`Optimizer`, `Standardizer`). State only what was measured, say what was not checked, and keep verified facts apart from ones read from a secondary source.
