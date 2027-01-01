# Milestone 6: release

Decisions are in [ADR 007](adr/007-release.md). What this milestone was proposed to hold is under "Next" in the [milestone 5 record](PROGRESS-m5-packaging.md).

## Status

**Prepared on 2027-01-01. The repository is still private: making it public is a step only its author takes.** The work is on the branch `users/m6-release`.

What the milestone shows, in short:

- **The repository has a licence.** MIT, chosen by the author, for the code and the documents. The dataset is not covered and has its own terms.
- **The training loop can be watched through the API.** `examples/watch_it_learn.py` trains one epoch at a time and, after each, saves the network, scores and evaluates it, serves it and asks it about three transactions. With seed 5 the smallest fraud of the validation part goes from a probability of 0.00001 after one epoch to 0.95 after twenty.
- **The project's own guard stopped the example, and was right to.** With the default seed the twentieth epoch wrote, byte for byte, the model whose test part was scored on 2026-12-29. The evaluation refused to choose for it a second time. Nothing was worked around: the published output uses another seed.
- **Thirty-four statements that later work had made untrue were corrected**, four of them in the README.
- **The Python versions the project claims are now the ones it is tried on**, here and on every push.

Every figure in this record is a validation figure. No test row was read in this milestone, and no scoring script was run with `--part test`.

## Phases

| Phase | Content | State |
|---|---|---|
| 1 | Decisions (ADR 007) | The licence, the form of the example and the way the milestone lands were chosen by the author. The rest is proposed |
| 2 | The licence | Done |
| 3 | The example: the loop with the API's answers | Done |
| 4 | Cleanup: statements that are no longer true, and what nothing uses | Done |
| 5 | Validation: a fresh clone, and the Python versions | See Evidence |
| 6 | What would become public, read once | Done. One finding, left to the author |
| 7 | An independent review of the whole repository | See Review |
| 8 | Making the repository public, and reading the public page | The author's |

## What was built

| File | Content |
|---|---|
| `LICENSE` | The MIT licence |
| `examples/watch_it_learn.py` | The loop, epoch by epoch, with the API asked after each |
| `tests/test_watch_it_learn.py` | Eleven tests of the example, on small files in the dataset's format |
| `docs/adr/007-release.md` | The decisions of this milestone |
| `pyproject.toml` | The licence, in the form packaging tools read |
| `.github/workflows/ci.yml` | The first and third job run once for every claimed Python version |
| `src/fraudnet/data/creditcard.py` | The download command answers `--help` instead of starting a download |
| `README.md` | A fifth result, what a reader can reproduce, the licence, and a status that no longer says "work in progress" |

## Results

### The example on the real data

Run on 2027-01-01 on the machine the project is developed on, from the repository root. Training and validation parts only.

```
python examples/watch_it_learn.py --seed 5
```

The complete output is in the README, under "Fifth result". In short, for the three watched transactions:

| Transaction | Amount | After epoch 1 | After epoch 10 | After epoch 20 |
|---|---|---|---|---|
| The smallest fraud of the validation part | 0.00 | 0.00001, flagged by neither rule | 0.68407, flagged by both | 0.94913, flagged by both |
| The largest fraud | 2,125.87 | 0.00118, flagged by neither | 0.00008, by neither | 0.00008, by neither |
| The largest genuine payment | 18,910.00 | below 0.000001, flagged by neither | the same | the same |

The figures are the probabilities the API answered, after the correction fitted on the validation part for that epoch's model. Each epoch has a calibration and a cut of its own. The two decisions rest on the two assumed prices: 10 for a false alarm, and the amount plus 20 for a missed fraud.

Over the whole validation part, 47,445 transactions of which 96 are fraud, the same twenty models decide as follows. These counts are read from each epoch's `evaluation.json`.

| After epoch | Validation average precision | Caught by the single cut | Its false alarms | Caught by the expected-cost rule | Its false alarms |
|---|---|---|---|---|---|
| 1 | 0.5451 | 54 | 7 | 0 | 0 |
| 10 | 0.8536 | 80 | 12 | 79 | 19 |
| 20 | 0.8615 | 79 | 11 | 79 | 27 |

- **The largest fraud never gets a probability above 0.0012.** The network does not find it at any epoch.
- **The largest genuine payment is never flagged.** Under the two assumed prices the expected-cost rule would stop a payment of 18,910.00 at a probability above 0.00053. The highest probability any of the twenty models gave it is 0.00000065.
- **After one epoch the expected-cost rule flags nothing at all.** The corrected probabilities of that model are still too low everywhere for the rule, while its cut already separates 54 frauds.
- **Twenty epochs, each saved, scored, evaluated and served, took 6.0 seconds**, measured once.

### The guard stopped the example at the model of seed 0

The first run used the default seed, 0. It printed nineteen lines and then stopped with the project's own refusal:

```
runs\watch\epoch-20: the test part has been scored with this model (from runs\m4\engine-seed0, on 2026-12-29T18:44:18+00:00), so the choices made for it on the validation part are frozen and evaluation.json is not written. Choosing again now would be choosing with the test part in view.
```

The model file the example had just written and the one milestone 4 wrote on 2026-12-27 have the same SHA-256, `3bc8b227…5404f3`. Two things follow.

- **The example's loop is the loop of `train_engine`, to the byte.** It was written from the same functions and had not been compared with anything when it ran. The guard made the comparison.
- **The rule of ADR 005 holds across folders and across scripts.** A model is named by the hash of its file, so a second script that arrives at the same model meets the same refusal.

Nothing was changed to get past the refusal. The output in the README is from seed 5, which is not one of the sixteen models in the log. It was run once and is shown as it came out. The refusal left `runs/watch/epoch-20` with a model, a summary and validation scores and no `evaluation.json`; the folder was then deleted with the rest of that trial.

### The first pick of transactions showed nothing

The first version watched the first fraud of the validation part in the file's order, its largest fraud, and its largest genuine payment. With seed 0, all three were answered "pass, pass" at every one of the nineteen epochs: the first fraud, of 451.27, is one the network never finds either.

The validation scores of those nineteen epochs were then read to see how the 96 frauds are answered from epoch to epoch. Of the 96, 43 change their decision at some epoch and 14 are never flagged by either rule. The pick was changed to three rules by amount alone: the smallest fraud, the largest fraud, the largest genuine payment. With seed 0 the smallest fraud is not flagged for five epochs and then is.

This is a choice of what to show, made on the validation part after looking at it. The rules need no model, and seed 5 was run only after they were fixed.

## Planted bugs

Fourteen bugs were planted in the example, one at a time, and its tests run against each.

| Planted | Caught |
|---|---|
| The API is asked about the previous epoch's run | Yes |
| The smallest fraud is picked with `argmax` | Yes |
| Rows are picked from the whole file, not from the validation part | Yes |
| The summary keeps the planned number of epochs | Yes |
| The cut and the rule are printed in each other's column | Yes |
| A new optimiser every epoch, so Adam forgets its averages | Yes |
| Every epoch shuffles with a generator of its own | Yes |
| The class weight is left out of training | **No, at first** |
| The amount sent is not the row's amount | Yes |
| The test part is read | Yes |
| The time of day is never sent | Yes |
| The last answer printed is the first one again | Yes |
| Only the first watched transaction is sent, three times | Yes |
| The model saved is not the one that was trained | Yes |

The one miss: the tests trained with the default class weight of 1, under which leaving the weight out changes nothing. The tests now train with settings none of which is a default (class weight, batch size, weight decay, layer sizes, learning rate, seed). All fourteen are caught.

## Cleanup

### Statements that were no longer true

A reader with no part in the work read every document, the workflow file and the docstrings in order, and reported 31 statements that later work had made untrue. Each was checked against the code or the later record before it was changed, and three more turned up on the way. All 34 are corrected. In the progress records the original sentence is kept and a dated note follows it, because a record says what was true when it was written.

The four in the README, which a visitor reads first:

| The README said | What is true |
|---|---|
| Half the fraud money is in 16 frauds that "are ranked far down by every model" | The 16 are the ones one network (PyTorch, seed 0) ranks below its 100 highest-scored transactions. The trees' cut reaches four of them: three of 1.00 and one of 571.48. Counted again from the saved validation scores on 2027-01-01 |
| With its default settings the tree library scored 0.45 | That was with its early stopping switched off. With it on, it scored 0.682 with one seed and 0.525 with another (ADR 005) |
| On the test part the corrected probabilities "count slightly too few" | Too few for the networks and the linear layer, between 94 and 102 where there were 115. For the trees, 118 |
| The test part "stays untouched until the evaluation milestone" | It was scored once, on 2026-12-29 |

The rest, by file: the decision records 001, 003, 004, 005 and 006 (a date or a tense each, and in 006 the milestone continuous integration arrived in, which is 3); four diagrams (two lacked a module that exists, one named a dashed line it does not have, one showed a plain comparison where the code allows for rounding); six docstrings and comments (`score_torch` missing from two statements of who imports PyTorch, two settings of the tree model changed where the text said one, a score that is the same alone as among others only to within rounding); `CLAUDE.md` (the exercises are no longer stubs, and reviews of every milestone found weak tests, not of two); and dated notes in the records of milestones 1 to 4.

### What nothing uses

A second reader searched for definitions, flags, parameters and settings that nothing refers to. The finding is that there is little.

| Found | Done |
|---|---|
| A lint exception in `engine/optim.py` for a variable "for exercise 2". The exercise is written and the variable is used | Removed |
| `python -m fraudnet.data.creditcard --help` started the real command, a download of 151 MB when the file is absent | The command now has a help text and refuses an unknown flag. Three tests |
| A tree model file, `model.pkl`, was ignored by git only under `runs/` | `*.pkl` is ignored everywhere, as `*.pt` and `*.npz` are |
| The author's private notes folder was kept out of git by a setting of one clone only | Ignored by the repository itself |
| Names a package re-exports that nobody imports from the package (all of `fraudnet.pytorch`, three others) | Kept. They are how a reader is meant to import, and cost nothing |
| Engine operations that only the tests use (`sigmoid`, `exp`, `log`, the `SGD` optimiser, the arithmetic other than addition and matrix product) | Kept. The engine is the teaching part, and ADR 002 lists them on purpose |
| The two places where the API answers 501 for an exercise that is not written | Kept. Both exercises are written, so only the tests reach them now, with stand-ins. They cost six lines and are what the exercise convention promises |
| A refusal in `serving.py` for runs written before a run recorded its kind | Kept. No new run can need it. Twenty-six run folders on the author's machine do, `runs/engine` among them |
| Five ignore rules that match nothing today (`build/`, `dist/`, three editors' folders) | Kept. They are the usual precautions |

No flag is parsed and never read, no name in an `__all__` is undefined, and no helper of the tests is unused.

## What would become public

Read on 2027-01-01, before anything was pushed from this milestone.

| What | How | Found |
|---|---|---|
| Every tracked file | Searched for names of other systems, local paths, user names, e-mail addresses | Nothing |
| Every line ever added, in all 24 commits | The same search, and for passwords, secrets, keys and tokens | Nothing |
| Every commit message | The same search | Nothing |
| The four pull requests: titles, descriptions, comments, reviews | The same search | Nothing. There are no comments and no reviews |
| Authors and committers of all commits | Listed | **Three merge commits carry the author's personal e-mail address.** The other 21 carry GitHub's private address |
| Branches, tags, releases, issues | Listed | One branch, `main`. No tags, releases or issues |
| The dataset, the run folders, the private notes | `git check-ignore` | All ignored, and none was ever committed |

The three commits are the merges of pull requests 2, 3 and 4, made with GitHub's merge button, which signs a merge with the account's primary address unless the account is set to keep it private. Two things can be done, and neither was: the account's e-mail setting can be changed so that future merges carry the private address, and the history can be rewritten, which replaces every commit from the first of the three onwards and needs a forced push over `main`. Both are the author's to decide.

Not read: the logs of past workflow runs, which become public with the repository. They are the output of the test commands on GitHub's own machines.

The workflow file was read for what a public repository changes. It has read-only permissions, uses no secrets, does not keep the checkout's credentials, and runs on `pull_request`, so a pull request from a fork runs without write access.

### Settings proposed for the author

None of these was changed.

| Setting | Proposal |
|---|---|
| Description | Keep: "Card fraud detection with a neural network built twice: from scratch in NumPy, then in PyTorch." |
| Topics | `neural-network`, `from-scratch`, `numpy`, `pytorch`, `autograd`, `backpropagation`, `fraud-detection`, `imbalanced-data`, `model-evaluation`, `fastapi`, `educational` |
| What protects `main` | A rule that forbids force pushes and deletion. Not a rule that demands a pull request: small commits go straight to `main` here, and CI runs on them |
| Workflows from forks | Require approval for all outside contributors, not only first-time ones |
| Wiki, Projects | Off. Both are empty |
| Issues | On if questions are welcome. The README promises no maintenance either way |

## Evidence

Run on 2027-01-01 in the project's environment (Python 3.12.1, NumPy 2.5.5, PyTorch 2.14.1, scikit-learn 1.10.0, FastAPI 0.170.4, pydantic 2.14.4, uvicorn 0.58.0, httpx2 2.18.4).

The fresh clone, the Python versions and the checks are being run as this is written. Their commands and results follow in the next commit on this branch.

## Review

Not yet held. It follows the validation.

## Decisions made during implementation

Beyond [ADR 007](adr/007-release.md):

- **The example refuses `--patience`.** It takes the flags the training scripts share, and early stopping has no meaning where every epoch is kept and shown.
- **Each watched transaction is sent in a request of its own.** The printed answers are then whole answers of the API, not parts cut out of a larger one. A transaction scores the same alone as among others, so nothing is lost.
- **The scoring script's own line of output is not shown.** `score_engine` prints a line for each file it writes, which the table has no room for. The example catches that line and nothing else.
- **The build tools' floor moved from setuptools 68 to 77**, the first version that reads a licence given as one name and a list of files. pip fetches the build tools itself when it installs the project.
- **The README's Python blocks are checked by the formatter.** `ruff format --check` reads them too, and refused a comment with three spaces before it.

## Open items

| Item | State |
|---|---|
| The decisions of ADR 006 | Still "Proposed". To be confirmed or changed by the author |
| The decisions of ADR 007 other than the licence, the example and the landing | Proposed. The author's to change |
| The personal e-mail address in three merge commits | The author's decision. See "What would become public" |
| The repository's settings | Proposed above. Not changed |
| Making the repository public | The author's step. No script or tool of this project makes it |
| Reading the public page as a signed-out visitor: the README, the diagrams, the links | After the switch |
