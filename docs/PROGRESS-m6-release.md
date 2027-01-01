# Milestone 6: release

Decisions are in [ADR 007](adr/007-release.md). What this milestone was proposed to hold is under "Next" in the [milestone 5 record](PROGRESS-m5-packaging.md).

## Status

**Done. Prepared on 2027-01-01, merged into `main` through pull request 5, and made public by its author the same day, a little before 17:05 UTC.** The work was done on the branch `users/m6-release`.

After the merge the author made three decisions. The decisions of ADR 006 are accepted as written. The e-mail address in three merge commits stays as it is. And the repository gets the security settings a public repository should have: three were set while it was private, and the other four within minutes of the switch. See "The security settings". The public page was then read as a signed-out visitor gets it: see "The public page".

What the milestone shows, in short:

- **The repository has a licence.** MIT, chosen by the author, for the code and the documents. The dataset is not covered and has its own terms.
- **The training loop can be watched through the API.** `examples/watch_it_learn.py` trains one epoch at a time and, after each, saves the network, scores and evaluates it, serves it and asks it about three transactions. With seed 5 the watched fraud, the first of seven with an amount of 0.00, goes from a probability of 0.00001 after one epoch to 0.95 after twenty. It is the slowest of the seven to be learnt.
- **The project's own guard stopped the example, and was right to.** With the default seed the twentieth epoch wrote, byte for byte, the model whose test part was scored on 2026-12-29. The evaluation refused to choose for it a second time. Nothing was worked around: the published output uses another seed.
- **Thirty-three findings of statements that later work had made untrue were corrected**, four of them in the README.
- **The Python versions the project claims are now the ones it is tried on**: on this machine on 2027-01-01, and in continuous integration on every pull request and every push to `main`.

Every figure in this record is a validation figure. No test row was read in this milestone, and no scoring script was run with `--part test`.

## Phases

| Phase | Content | State |
|---|---|---|
| 1 | Decisions (ADR 007) | The licence, the form of the example and the way the milestone lands were chosen by the author. The rest is proposed |
| 2 | The licence | Done |
| 3 | The example: the loop with the API's answers | Done |
| 4 | Cleanup: statements that are no longer true, and what nothing uses | Done |
| 5 | Validation: a fresh clone, the Python versions, and continuous integration | Done: see Evidence |
| 6 | What would become public, read once | Done. One finding, which the author decided to leave as it is |
| 7 | Two independent reviews: of the change, and of what a stranger is told | Done. Both asked for changes, and all were made: see Review |
| 8 | Making the repository public, and reading the public page | The author made it public on 2027-01-01. The page was read signed out the same day |

## What was built

| File | Content |
|---|---|
| `LICENSE` | The MIT licence |
| `docs/assets/watch-it-learn.gif` | The animation at the top of the README, added after the merge: see "The animation" |
| `examples/watch_it_learn.py` | The loop, epoch by epoch, with the API asked after each |
| `tests/test_watch_it_learn.py` | Sixteen tests of the example, on small files in the dataset's format |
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
| The smallest fraud of the validation part: the first of seven at 0.00 | 0.00 | 0.00001, flagged by neither rule | 0.68407, flagged by both | 0.94913, flagged by both |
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
- **Twenty epochs, each saved, scored, evaluated and served, took 6.0 seconds** in the first run, and 9.0 in the second, which is the run the README now shows. Nothing but the time differs between the two.

### The animation

Added on 2027-01-01, after the merge, at the author's request: a GIF of 30 seconds at the top of the README. The request named a replay harness and a dashboard, and the repository has neither; asked what was meant, the author chose the example in a terminal.

- **It is a run, not a drawing of one.** `python examples/watch_it_learn.py --seed 5` was run again and every line it printed was recorded, 63 lines in 9.7 seconds for the whole command. Apart from the time taken, "9.0 seconds" where the first run said 6.0, the lines are the ones already in the README: the same probabilities, decisions and model hashes. The GIF is drawn from that record and from nothing else.
- **The pace is not the run's own.** The run waits two seconds while the dataset is read and then prints its twenty table lines in under seven. In the GIF a line appears every 0.65 seconds, the tenth epoch stays nearly twice as long because that is where an answer changes, and each of the API's two whole answers stays 2.8 seconds. The caption says that the run was replayed over 30 seconds and took 9.
- **Nothing is added to the text.** No colour marks "flag", because the example prints none. The command is shown being typed after a `$`, as the README writes commands.
- **The README's text block was brought into line with it**: the one line that gives the time now reads 9.0 seconds, so the block and the GIF are the same run.

```
watch-it-learn.gif: 42 frames, 30.0 s, 927x756, 198 KB, font CascadiaMono.ttf
PASS  is a GIF: GIF
PASS  lasts 30 seconds, to a tenth: 30.00 s
PASS  repeats without end: 0
PASS  is at most 1,000 pixels wide: 927x756
PASS  is under 1 MB: 198 KB
PASS  no frame shorter than 0.1 s: 110 ms
```

The tool writes 42 frames and the file holds 41: the last two are the same screen and are stored as one. Three frames were also looked at: the command being typed, the table at the tenth epoch, and the last screen with both answers.

The tool that draws it is not in the repository. It needs Pillow, which the project does not depend on, and like the other one-off checks of these records it is described here and not kept as code. What it does: it reads the recorded lines, shows them in a window of 36 lines of 99 characters that scrolls as a terminal does, and gives each step the time listed above.

Not checked: how the GIF looks on GitHub's page, which can only be seen once the commit is there, and on a narrow screen, where GitHub scales it down. (Seen on the public page later the same day: see "The public page". A narrow screen is still not tried.)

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

### The smallest fraud is one of seven, and the slowest of them

Seven frauds of the validation part have an amount of 0.00. The rule takes the first in the file's order. The independent check of this record looked at the other six, which had not been done before the output was put in the README. With seed 5, counted from each epoch's saved validation scores and its own choices:

| The seven, in the file's order | First flagged by the single cut | First flagged by the expected-cost rule | Probability after epoch 20 |
|---|---|---|---|
| 1, the one watched | After epoch 10 | After epoch 10 | 0.949 |
| 2 | After epoch 1 | After epoch 2 | 0.942 |
| 3 | After epoch 1 | After epoch 2 | 0.948 |
| 4 | After epoch 1 | After epoch 2 | 0.947 |
| 5 | After epoch 1 | After epoch 2 | 0.826 |
| 6 | After epoch 10 | After epoch 12 | 0.139 |
| 7 | After epoch 1 | After epoch 3 | 0.845 |

Five of the other six are found after the first epoch. The watched row shows that a fraud can be learnt late, and it is not how a fraud of 0.00 usually goes. The README now says so beside the output. The rule was not changed a second time: a rule picked because its row looks typical would be a third look at the same rows.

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

The independent review then planted bugs of its own and found twelve more that the eleven tests of that moment let through. They are listed under Review. With the five tests added for them, all twenty-six are caught.

## Cleanup

### Statements that were no longer true

A reader with no part in the work read every document, the workflow file and the docstrings in order, and reported 31 findings, several of which name the same untrue statement in two or three places. Each was checked against the code or the later record before it was changed, and two more turned up on the way. All 33 are corrected. In the progress records a dated note follows the original sentence, because a record says what was true when it was written. There are three exceptions. Two sentences in the summary of the milestone 4 record, which that record's own tables contradict, were rewritten, each with a note that says what it said before. And the row for milestone 6 among the open items of the milestone 5 record was brought up to date, as such rows are.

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
| `python -m fraudnet.data.creditcard --help` started the real command, a download of 151 MB when the file is absent | The command now has a help text and refuses an unknown flag. Four tests |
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

The three commits are the merges of pull requests 2, 3 and 4, made with GitHub's merge button, which signs a merge with the account's primary address unless the account is set to keep it private. Two things can be done, and neither was: the account's e-mail setting can be changed so that future merges carry the private address, and the history can be rewritten, which replaces every commit from the first of the three onwards and needs a forced push over `main`. Both are the author's to decide. On 2027-01-01 the author decided to leave the three commits as they are.

Not read: the logs of past workflow runs, which become public with the repository. They are the output of the test commands on GitHub's own machines.

The workflow file was read for what a public repository changes. It has read-only permissions, uses no secrets, does not keep the checkout's credentials, and runs on `pull_request`, so a pull request from a fork runs without write access.

### Settings proposed for the author

This is the proposal as it was made. What became of the part of it that concerns security is in the next section. The rest was not changed.

| Setting | Proposal |
|---|---|
| Description | Keep: "Card fraud detection with a neural network built twice: from scratch in NumPy, then in PyTorch." |
| Topics | `neural-network`, `from-scratch`, `numpy`, `pytorch`, `autograd`, `backpropagation`, `fraud-detection`, `imbalanced-data`, `model-evaluation`, `fastapi`, `educational` |
| What protects `main` | A rule that forbids force pushes and deletion. Not a rule that demands a pull request: small commits go straight to `main` here, and CI runs on them |
| Workflows from forks | Require approval for all outside contributors, not only first-time ones |
| Wiki, Projects | Off. The wiki is off already; Projects is on and empty |
| Issues | On if questions are welcome. The README promises no maintenance either way |

### The security settings

On 2027-01-01, after the merge, the author asked for the settings that protect a public repository. The repository was still private then, on GitHub's free plan, and GitHub sets four of them only on a public repository. Three were put in place at once. The other four were refused, and were set at about 17:05 UTC, a minute or two after the author made the repository public. All seven were then read back from GitHub.

| Setting | State | How it is known |
|---|---|---|
| Alerts when a library the project lists has a known vulnerability (Dependabot) | **Turned on** | Read back: GitHub answers 204 for the repository's alerts, where it answered 404 before |
| Which actions a workflow may use | **Limited to GitHub's own.** The workflow uses two, `actions/checkout` and `actions/setup-python`, and both are GitHub's | Read back: `allowed_actions` is `selected`, `github_owned_allowed` is true and `verified_allowed` false. All nine jobs passed under it when the run for the merge commit, `55d1581`, was run a second time |
| What a workflow's token may do | Read only, and it may not approve a pull request. It was so already and was not changed | Read |
| A rule for `main`: no force push and no deletion | **Set after the switch.** Refused while private: "Upgrade to GitHub Pro or make this repository public to enable this feature." | Read back: the rules that apply to `main` are `deletion` and `non_fast_forward`, from one active ruleset, "Protect main", with nobody allowed to bypass it, the owner included |
| Approval before a pull request from a fork may run workflows, for every outside contributor | **Set after the switch.** Refused while private: "Fork PR approval is not allowed for private repositories." | Read back: `all_external_contributors`. GitHub's own setting at the switch was first-time contributors only |
| Secret scanning, and the refusal of a push that holds a secret | **Set after the switch.** GitHub had left both off | Read back: both `enabled`. No alert was open when it was read |
| A private way to report a vulnerability | **Set after the switch** | Read back: enabled |

The rule for `main` forbids two things and demands nothing else. It does not ask for a pull request or for passing checks, because small commits go straight to `main` here and are checked after they land.

The four that waited were set with these commands. Their form had been read from GitHub's documentation of its REST API, version 2026-03-10, and GitHub accepted each as written.

```bash
gh api -X POST "repos/{owner}/{repo}/rulesets" --input - <<'JSON'
{
  "name": "Protect main",
  "target": "branch",
  "enforcement": "active",
  "conditions": {"ref_name": {"include": ["~DEFAULT_BRANCH"], "exclude": []}},
  "rules": [{"type": "deletion"}, {"type": "non_fast_forward"}]
}
JSON
gh api -X PUT "repos/{owner}/{repo}/actions/permissions/fork-pr-contributor-approval" -f approval_policy=all_external_contributors
gh api -X PATCH "repos/{owner}/{repo}" --input - <<'JSON'
{"security_and_analysis": {"secret_scanning": {"status": "enabled"}, "secret_scanning_push_protection": {"status": "enabled"}}}
JSON
gh api -X PUT "repos/{owner}/{repo}/private-vulnerability-reporting"
```

Not set, and left to the author: GitHub's code scanning, which is free for a public repository and adds a workflow of GitHub's own that runs on every push and once a week; and Dependabot's own pull requests for vulnerable libraries, which GitHub reports as off. The alerts are on.

What the rule for `main` was not tested against: nobody tried a force push or a deletion to see it refused. It was read back, not provoked.

### The public page

Read on 2027-01-01, minutes after the switch, with no login: first by plain requests, then in a browser that was not signed in.

| What | Found |
|---|---|
| The repository's page | Answers without a login and shows the README. GitHub names the licence: MIT |
| The GIF at the top of the README | Served as an image of 202,421 bytes, the same bytes as the committed file. In the browser it plays inside GitHub's own player for animated images, 927 by 756 pixels shown 795 wide, and a frame of it was looked at and is legible |
| The link in the caption | Lands on the heading of "Fifth result" |
| The README's 35 links to files and folders of the repository | All answer |
| Its two links to other sites, PyTorch's install page and the dataset's page | Both answer |
| The five pages of diagrams | All 13 Mermaid diagrams are drawn: three each in `serving.md`, `data-pipeline.md` and `pytorch-training.md`, two each in `engine.md` and `evaluation.md`. The import picture of `serving.md`, which the cleanup had changed without drawing it, was looked at and shows the added `scoring.py` |
| The licence file, the Actions page, the pull requests, the security page | All answer |

What is public besides `main`: the merged branch `users/m6-release`, which holds nothing `main` does not, the five pull requests with their descriptions, and the logs of past workflow runs.

Not checked: a narrow screen, the dark and the light theme side by side, and any page of the repository beyond those named here.

## Evidence

Run on 2027-01-01 in the project's environment (Python 3.12.1, NumPy 2.5.5, PyTorch 2.14.1, scikit-learn 1.10.0, FastAPI 0.170.4, pydantic 2.14.4, uvicorn 0.58.0, httpx2 2.18.4).

```
python -m pytest -q         907 passed in 159 seconds
ruff check                  All checks passed!
ruff format --check         104 files already formatted
```

The suite had 887 tests before this milestone. The new ones are 16 for the example and 4 for the download command.

### A fresh clone

The branch was cloned into an empty folder on the same machine, a new virtual environment was made there with Python 3.12.1, and every command of the README was run as written, in the README's order. It is not "a machine that has never held the project": it is the same laptop, with nothing of the project but the clone. The libraries were installed fresh and came out newer than the project's own: NumPy 2.6.0, PyTorch 2.16.0 (the CPU build), FastAPI 0.170.9.

| Command | What came out |
|---|---|
| `pip install -e ".[dev]"`, then `pytest` | Installed in 37 seconds. 566 passed, 28 skipped, in 80 seconds |
| PyTorch (CPU build), `.[trees]`, `.[api]`, then `pytest` | 889 passed, 13 skipped, in 139 seconds. The skipped ones need the dataset, which was not there yet, or a graphics processor |
| `python -m fraudnet.data.creditcard` | Downloaded 150,828,752 bytes, checksum verified: 284,807 transactions over 48.0 hours, 492 frauds (0.173%) |
| `python -m fraudnet.train_engine` | Validation average precision 0.8520; 79 of 96 validation frauds caught at a probability of 0.5, 15 false alarms |
| `python -m fraudnet.train_engine --hidden --run-dir runs/linear` | 0.8548; 61 of 96 caught, 2 false alarms |
| `python -m fraudnet.train_torch` | 0.8589; 79 of 96 caught, 12 false alarms |
| `python -m fraudnet.train_torch --resume` | Nothing was left to continue: it wrote the same result again |
| `python -m fraudnet.pytorch.parity` | Largest difference in any weight after 20 epochs 2.2e-16; in an epoch's training loss, relative, 2.4e-16; validation average precision identical in every epoch |
| `python -m fraudnet.train_trees` | 0.8258; 73 of 96 caught, 18 false alarms |
| The three scoring scripts | Each wrote the scores of 47,445 validation rows, 96 of them frauds |
| `python -m fraudnet.evaluate runs/engine runs/torch runs/trees --baseline runs/trees` | Cost at 0.5, at the cheapest cut and by the expected-cost rule: engine 5,889.21, 5,858.21 and 5,928.21; PyTorch 5,859.21, 5,839.21 and 5,547.73; trees 6,383.87, 5,514.73 and 5,872.32 |
| `python -m fraudnet.serve`, then the README's request, run from the README's own text | `/health` names the model `3bc8b227…5404f3`. The answer is the README's, digit for digit: a logit of -7.2843345982181535 and a probability of 0.00016299523936662635, flagged by neither rule. `/model` gives 81 caught and 16 false alarms for the cut, 80 and 21 for the rule. `/docs` answers 200 |
| `python examples/watch_it_learn.py`, with the default seed | Ran to the end: twenty epochs in 9.5 seconds. The model of its twentieth epoch is `3bc8b227…5404f3` again |
| The README's "engine in a few lines" | Ran |

- **The model the README names was trained again from nothing but the clone.** The clone's `train_engine` wrote a model file with the SHA-256 the README prints, on a newer NumPy than the one the README was written with, and the service gave the README's answer to the last digit. The figures of the trees match the README's table too, which has one tree model. That is one laptop. Another machine was not tried, and the model card does not promise the same bytes there.
- **On a copy that has never scored its test part, the example runs to the end with the default seed.** That is what the README says, and it had not been tried until now.
- **The first run after installing took longer than the README says.** `train_torch` took 18 seconds where the README says about 12, `parity` 22 where it says about 15, and `train_trees` 7 where it says about 3. Run a second time they took 11.7, 16.6 and 4.0 seconds. The README's times are for a machine that has run the commands before, and it is left as it is.
- **After all of it the clone had no change for git to see.** Everything the commands write is ignored.

Every figure in this table is a validation figure. Nothing was run with `--part test`, and the clone holds no log of test-part scorings.

### The Python versions

Each was tried in a new environment on this machine, with the whole suite, on 2027-01-01. "NumPy alone" is what the first job of continuous integration installs, and "with the `api` extra" what the third installs.

| Python | NumPy | Installed | Result |
|---|---|---|---|
| 3.10.20 | 2.2.6 | NumPy alone | **571 passed, 1 failed**, on the code as it was before the floor moved. No longer claimed: see below |
| 3.11.15 | 2.4.6 | NumPy alone | 572 passed, 22 skipped |
| 3.11.15 | 2.4.6 | With the `api` extra | 640 passed, 19 skipped |
| 3.12.1 | 2.5.5 | Everything: PyTorch, scikit-learn, FastAPI | The project's environment: the first block of this section |
| 3.12.1 | 1.26.4, the lowest the project allows | NumPy alone | 572 passed, 22 skipped |
| 3.13.12 | 2.6.0 | NumPy alone | 572 passed, 22 skipped |
| 3.13.12 | 2.6.0 | With the `api` extra | 640 passed, 19 skipped |
| 3.14.3 | 2.6.0 | NumPy alone | 572 passed, 22 skipped |
| 3.14.3 | 2.6.0 | With the `api` extra | 640 passed, 19 skipped |

These runs were made before the review added five tests to the example, so the counts with the `api` extra are five short of what the same environments give now.

**Python 3.10 is no longer claimed.** The test that fails there is `test_serving_opens_the_three_files_of_the_run_and_never_the_dataset`. It records every file the service opens by putting a recording function in place of `open` and `io.open`, and on 3.10 `pathlib` keeps its own reference to the opener, so the reading of `metrics.json` and `evaluation.json` is not seen. The service did the same thing on 3.10 as elsewhere; it was the test's way of watching that did not work there. `pyproject.toml` now asks for 3.11, which is also the oldest version the `api` extra installs on. Python 3.10 reached the end of its life in October 2026.

That result is of the code before the floor moved. With the floor at 3.11 the linter asked for `datetime.UTC` in place of `timezone.utc` in `scoring.py`, and 3.10 has no such name. The independent check ran the committed code on 3.10 and found that it no longer imports: six errors while the tests are collected. So 3.10 is not merely unclaimed. It does not work.

**Not tried:** PyTorch and scikit-learn on any Python but 3.12. Anything on Linux or macOS on this machine; continuous integration runs on Linux. A version newer than 3.14.

### Continuous integration

The new jobs ran for the first time on 2027-01-01, on pull request 5, for the commit `9a2978f`. All nine passed on that first run, on GitHub's Linux machines. It is the first run of this project's code on Python 3.11, 3.13 and 3.14 anywhere but the machine it was written on.

| Job | Python | Result |
|---|---|---|
| Lint, and tests with NumPy alone | 3.11, 3.12, 3.13, 3.14 | On each: both lint checks pass, 566 passed, 28 skipped |
| Tests with PyTorch and scikit-learn | 3.12 | 821 passed, 16 skipped, with NumPy 2.6.0, PyTorch 2.16.0 (the CPU build) and scikit-learn 1.10.0 |
| Tests of the scoring API, with FastAPI and without PyTorch | 3.11, 3.12, 3.13, 3.14 | On each: 639 passed, 25 skipped, with FastAPI 0.170.9, pydantic 2.14.4, uvicorn 0.58.0 and httpx2 2.18.4 |

The skipped tests are the ones that need a library the job leaves out, the dataset, or a graphics processor. The sixteen tests of the example run in the third job only.

### What the passing tests establish, and what they do not

- They establish that the example's loop trains the network `train_engine` trains, on small files: the weights after each epoch are equal, and the summaries are equal but for the folder's name and the time an epoch took. On the real data the same was seen once, by the hash of the model file.
- They establish that the answers in the table are those of each epoch's own run, sent one to a request through the web layer, and that the printed table is the table of those answers.
- They do not establish anything about the real data. No test reads it. The output in the README was produced once, by hand, and a change to the example is not checked against it.
- They do not run without the `api` extra. Where FastAPI is not installed the sixteen tests of the example are skipped, so only the third job of continuous integration runs them.

## Review

Two readers with no part in the work read the first commit of the branch, each in a context of its own. One reviewed the change for defects and was told to plant bugs. The other checked what the repository now tells a stranger against the evidence on disk. Both were asked for correctness and for gaps against the stated requirements, and not for style.

### The review of the change

Its verdict was that changes were needed: the code did what it claimed, apart from one error path, and the tests let too much through. It ran every bug below on a copy of the example and saw the eleven tests of that moment pass.

| | Finding | What was done |
|---|---|---|
| 1 | **Nothing tested the table the example prints**, which is its whole output. The tests passed with every line repeating the first epoch, with the lines never printed, with them printed where nobody sees them, with "a fraud" and "genuine" exchanged, and with the three names in reverse order | One new test reads what `main` prints and compares the list of what is watched, the heading and every line with the epochs returned and with the three rows picked by hand |
| 2 | **Nothing tested that the web layer is asked, one transaction to a request.** The tests passed when the answers were built from `Scorer` without FastAPI, which ADR 007 rules out, and when all three were sent in one request | One new test records every request: six for two epochs, each to `/score` with one transaction, and each answer kept is the one the web layer gave |
| 3 | **Nothing tested that the project's refusal stops the example.** With the refusal caught and the loop going on, every test passed, though `CLAUDE.md` says it is never to be worked around | One new test writes a log entry by hand for the second epoch's model, just before that epoch is evaluated. The example must stop there with the refusal, leave that epoch without an evaluation, and not start a third. No test row is scored for it |
| 4 | **The order in which a run is saved was not tested here.** Writing the summary before the model passed every test | Two new tests, like those of `train_engine`: a failure while the summary is written leaves the model and no summary, and a failure while the model is saved leaves the earlier model and no summary |
| 5 | **A missing test-client library gave a traceback, not the message that says what to install.** Starlette raises `RuntimeError` for it, and the example caught `ImportError` only | Both are caught |
| 6 | **Ties were tested for frauds only, and the prices printed under the table were not tied to the prices used** | The tie test covers the genuine payments. The example now holds the two prices in one place, and the new test of the table compares the printed prices with each epoch's `evaluation.json` |
| 7 | **The README said all the learning in the project happens in the engine's loop.** The PyTorch network learns in a loop of its own, and the trees in scikit-learn | The sentence now speaks of the from-scratch network |

What the review confirmed without a finding: on the real data with seed 5, the model of the twentieth epoch is byte for byte the file `train_engine` writes; the test part is not read, and the log of its scorings was the same file before and after; the table in the README matches a fresh run of seed 5 but for the time taken; the download command is unchanged when no flag is given; the time format of the log is unchanged; the package builds with the licence and the new floor, and the workflow file is valid.

The sixteen tests now catch all twenty-six planted bugs.

### The check of what a stranger is told

Its verdict was also that changes were needed. Every measured figure held: all twenty lines of the README's table, both model hashes, the four quoted limits, the counts for epochs 1, 10 and 20, the counts of tests, commits, pull requests and merge commits, every link, and the licence text, which is the standard one. None of the twenty models of seed 5 is among the sixteen in the log. What did not hold were sentences that said more than the evidence.

| | Finding | What was done |
|---|---|---|
| 1 | **"On 3.10 one test fails, and the fault is in the test" was false of the committed code.** The same commit had put `datetime.UTC` into `scoring.py`, which 3.10 does not have. On 3.10 the code no longer imports | ADR 007 and this record now say that the result is of the code before the floor moved, and that 3.10 does not work now |
| 2 | **"Picked by their amounts alone" hid a tie.** Seven validation frauds share the amount 0.00, the file's order decides which is shown, and the one shown is the slowest of the seven to be learnt | Confirmed, and counted again: see "The smallest fraud is one of seven". The README says it beside the output, and ADR 007, `CLAUDE.md` and this record name the tie |
| 3 | **The README pointed to this record for what was tried on which Python version, and the record did not have it yet** | It has it now: see Evidence |
| 4 | **"On every push" was wrong twice.** The workflow runs on pull requests and on pushes to `main`, and the jobs for the other versions had never run | The wording is corrected in the README, ADR 007, `pyproject.toml` and this record. The first run is recorded under Evidence when it is known |
| 5 | **"The original sentence is kept and a dated note follows" was not true of three places** in the records of milestones 4 and 5 | The Cleanup section now names the three exceptions |
| 6 | **"The seeds the tables name": no table in the README names its seeds**, and two checks in it have no command | The README gives the seeds, 0 to 4, and says which two checks are described in the progress records only |
| 7 | **"The whole suite has passed on every claimed version" was too much.** The tests that need PyTorch or scikit-learn ran on 3.12 only | ADR 007 and `pyproject.toml` say which tests ran where |
| 8 | **"Can be trained again by anyone" rested on one laptop**, and the model card declines to promise that | The sentence now says what was done and where |
| 9 | **One test needs more than 6 GB of memory.** `test_a_random_ranking_scores_about_a_half_whatever_the_fraud_rate`, at a fraud rate of a half, compares 20,000 frauds with 20,000 genuine rows. It failed in two of the reviewer's five runs when they ran side by side | Measured here: a peak of 6.33 GB for that one call, 1.19 GB at a rate of 0.05. The test now uses fewer rows where the frauds are many (4,000 and 12,000), which leaves the tolerance about five standard deviations wide or more in the two cases that changed; the peak is 0.06 GB. `roc_auc`, the author's exercise 7, is not touched. On the real validation part it compares 96 frauds with 47,349 genuine rows and needs little |

Finding 9 looked like a reason why the whole suite sometimes takes three times as long as at other times, which the milestone 5 record left unexplained. On this machine it is not: the suite took 160 seconds before the test was made smaller and 159 after. A machine short of memory was not tried.

### What a review of tests is worth

Milestone 5 ended on a test that carved out the awkward case. This one ended on tests that checked everything the example returns and nothing it shows. The example's purpose is what it prints, and a person reads the table, not the list the function hands back. The fourteen bugs planted first were all in what the example computes; none was in what it prints, because whoever wrote the tests and the bugs had the same blind spot.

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
| The decisions of ADR 006 | Accepted by the author on 2027-01-01, as written |
| The decisions of ADR 007 other than the licence, the example and the landing | Proposed. The author's to change |
| The personal e-mail address in three merge commits | Decided on 2027-01-01: it stays as it is |
| The repository's security settings | All seven are set and read back: see "The security settings" |
| Topics, Projects, Issues | Proposed above. Not changed |
| Making the repository public | Done by the author on 2027-01-01 |
| Reading the public page as a signed-out visitor: the README, the diagrams, the links | Done on 2027-01-01: see "The public page" |
| GitHub's code scanning | Not set. The author's choice |
