# ADR 007: Releasing the repository: a licence, an example, and what is claimed

## Status

Accepted in part, 2027-01-01. The repository's author chose the licence, the form of the example and the way the milestone lands on that day. The other decisions below are proposed and built, and are the author's to change. Making the repository public is not decided here: it is a step only the author takes. (The author took it on 2027-01-01.)

## Context

Five milestones built the project in a private repository. Milestone 6 prepares it to be read by strangers. Three things change when it is public.

- **A reader has no stated right to use the code.** The repository had no licence. Without one, the default is that nothing may be copied or reused.
- **A reader cannot ask what a sentence means, or whether it is still true.** The documents were written over ten days, one milestone after another, and later work made some earlier sentences untrue.
- **A reader will try the commands on another machine and another version of Python.** Until now everything had run on one laptop and on Python 3.12 only, there and in continuous integration. `pyproject.toml` allowed 3.10 and later without any of that having been tried.

The author also asked for one addition: a way to show the training loop together with what the scoring API answers.

## Decision

### 1. The licence is MIT, for the code and the documents

Chosen by the author. The MIT licence is short, it is what readers of a small learning project expect, and it matches the libraries this code sits beside: FastAPI is under MIT, and NumPy, PyTorch and scikit-learn are under the similar BSD licence. One licence covers the code and the prose, so a reader has one file to read.

The dataset is not covered. It is not in the repository, it is downloaded from its publishers, and it has its own terms, given under "Data attribution" in the README and in [ADR 003](003-dataset.md).

Considered and not taken:

| Alternative | Why not |
|---|---|
| Apache 2.0 | It adds an explicit grant of patent rights and a duty to state changes. That matters for code a company builds a product on, which this is not |
| BSD, three clauses | The same freedoms as MIT plus a ban on using the author's name to endorse derived work. Nothing here calls for it |
| MIT for the code and Creative Commons Attribution for the documents | More exact for prose, at the cost of two licences and a rule for which file falls under which |

### 2. The example lives outside the package and asks the real web layer

`examples/watch_it_learn.py` calls `train_one_epoch` in a loop. After every epoch it saves the network as a run of its own, scores the validation part, evaluates it, opens the run as the service does, and sends the web layer three raw transactions.

- **It is not a module of `fraudnet`.** It has to import `serve.py` to get the API's own answer, and [ADR 006](006-scoring-api.md) rules that nothing in the package imports `serve.py`. That rule is kept. A script beside the package is a user of it, as the tests are.
- **It asks through FastAPI's test client, inside its own process.** That runs the service's checks, handlers and JSON without opening a port. Starting the real service after every epoch would mean twenty processes and twenty ports for the same bytes.
- **It does not print what `Scorer` returns and call it the API's answer.** The numbers would be the same, and a test holds that they are. But the shape of an answer is made in `serve.py`, and an example that rebuilt that shape would be a second version of it.
- **It has no step of its own.** It calls the functions the scripts call. The one thing it repeats is the eight lines with which `train_engine` writes a finished run, because `train_engine` offers them only as part of a whole training. Changing `train_engine` for the sake of an example was judged worse than repeating eight lines under a test: `tests/test_watch_it_learn.py` compares every epoch's folder with what `train_engine --epochs N` writes, weight for weight and key for key.

### 3. Every epoch is saved as a complete run

Each epoch's folder holds a model, its summary, its validation scores and its evaluation, so any epoch can be served afterwards with `python -m fraudnet.serve --run-dir runs/watch/epoch-NN`. The summary of epoch N records `--epochs N`: the settings that train that very model again. The cost is about one megabyte a folder, in a directory git ignores.

An untrained network, "epoch 0", is not saved. A summary needs a training loss, and an untrained network has none.

### 4. The watched transactions are picked by amount alone

The smallest fraud of the validation part, its largest fraud, and its largest genuine payment. The rules need no model, so the same rows are watched whatever is trained.

Seven validation frauds share the smallest amount, 0.00, and the first in the file's order is taken. It is the slowest of the seven to be learnt: five of the other six are flagged after the first epoch. The README says so beside the output, so that the row is not read as typical.

The rules themselves were chosen after looking at the validation part, and changed once: see the progress record. That is a choice made on validation, like every other choice in the project. The test part has no part in it.

### 5. The output shown in the README is from seed 5

With the default seed, 0, the example's twentieth epoch is byte for byte the seed 0 model of milestone 4, whose test part was scored on 2026-12-29. On the author's machine the project therefore refuses to write that epoch's `evaluation.json`, as [ADR 005](005-evaluation.md) rules, and the example stops there. The refusal is correct and is not worked around. Seed 5 is not one of the sixteen models whose test part was scored. It was run once and its output is shown as it came out.

The default seed of the example stays 0, as in every other script. On a copy of the repository whose test part has never been scored, the default runs to the end.

### 6. What is claimed about Python versions is what was tried

`pyproject.toml` claims only versions on which the tests have passed: those that need NumPy alone and those of the API on every claimed version, those that need PyTorch or scikit-learn on 3.12 only. Continuous integration runs the same on every pull request and every push to `main`, so the claim cannot go stale unnoticed.

The floor is raised from 3.10 to 3.11. Tried on 3.10 before the floor moved, one test of 572 failed, and the fault was in the test, not in the service: it records every file the service opens by replacing `io.open`, and the `pathlib` of 3.10 does not open through it. The test could have been repaired. It was not, because 3.10 reached the end of its life in October 2026 and the `api` extra cannot be installed on it, so the example and the service were never available there. Once the floor had moved, the linter replaced one name in `scoring.py` with a newer one that 3.10 does not have, `datetime.UTC`. The code as it stands therefore does not import on 3.10 at all. What was tried on each version is in the progress record.

### 7. The README says what a reader can reproduce

Everything on the training and validation parts can be run again from a seed. The figures of the test part cannot be repeated as a fresh measurement: they were taken once, on the author's copy, and they are now known. A reader who scores the test part of their own copy makes an opening of their own, in a log of their own.

## What is deliberately not built

- **The history is not rewritten.** Three merge commits carry the author's personal e-mail address where the other commits carry GitHub's private one. Removing it means replacing every commit from the first of them onwards and pushing over `main`. Whether that is worth it is the author's decision, and this milestone does not do it. (Decided on 2027-01-01: the author leaves the three commits as they are.)
- **No package on PyPI, no release tag, no container image.** The project is read and run from a clone. ADR 006 gives the reasons for the image.
- **No contribution guide, code of conduct or security policy.** They promise a maintained project. This is a finished learning project, and the README says so. They are easy to add if readers turn up.
- **No model is committed.** As before: a model is trained from the data in seconds, and a committed model could not be told from one whose test part has been scored.

## Consequences

- A reader may use the code, and knows the dataset comes under other terms.
- The repository has a folder of examples with one file in it. The import rules of the package are unchanged and still hold; the example is outside them, like the tests.
- The example depends on the `api` extra and on the dataset, so only the third job of continuous integration runs its tests, on small files in the dataset's format. Its run on the real data is recorded in the progress record and is not repeated by any test.
- The example and `train_engine` must be changed together wherever they save a run. A test fails if they are not.
- On the author's machine the default command of the example stops at its twentieth epoch. The README and the example's own documentation say so and say why.
- Continuous integration runs more jobs than before, one for each claimed Python version.
