# Milestone 2: the from-scratch network on real transactions

Progress record for the second milestone of the plan in [ADR 001](adr/001-build-the-network-twice.md). The dataset and the split are decided in [ADR 003](adr/003-dataset.md). The pipeline is drawn in [diagrams/data-pipeline.md](diagrams/data-pipeline.md).

## Status

Built, reviewed and tested on 2026-12-24. The from-scratch network now trains on 144,786 real card transactions in about five seconds and is measured on later transactions it did not train on.

The headline result is a plain one. On the validation part, the network ranks frauds no better than a single linear layer trained the same way: an average precision of 0.859 against 0.856, a difference well inside the noise. Both are far above chance, which is 0.002. The network does catch more frauds at the default cut-off, at the price of some false alarms. [ADR 001](adr/001-build-the-network-twice.md) committed to reporting comparisons as they come out, and this is the first one.

Two small pieces were deliberately left unwritten as exercises. The repository author wrote both: the time-of-day feature on 2026-12-25 and the early-stopping rule on 2026-12-26. What each changed on the real data is under Results. Neither is needed for the headline result above, and no open items remain.

## Phases

| Phase | State |
|---|---|
| Choose the dataset and record the decision ([ADR 003](adr/003-dataset.md)) | Done |
| Download with a checksum, and load with format checks (`data/creditcard.py`) | Done |
| Split by time (`data/split.py`) | Done |
| Features and scaling (`data/preprocess.py`, `data/pipeline.py`) | Done. The time-of-day feature, exercise 3, was written on 2026-12-25 |
| Mini-batches and the epoch loop (`data/batches.py`, `training.py`) | Done. The early-stopping rule, exercise 4, was written on 2026-12-26 |
| Average precision and confusion counts (`metrics.py`) | Done |
| Command-line training script (`train_engine.py`) | Done |
| Train on the real data and record the result | Done |
| Independent review, and fixes for what it found | Done |

## Results

All figures are for the validation part: 47,445 transactions from hours 24 to 36, of which 96 are fraud. The test part has not been scored. (True when this was written. The test part was scored once, on 2026-12-29: see the [milestone 4 record](PROGRESS-m4-evaluation.md).)

The measure is average precision, the area under the precision-recall curve. It is used because accuracy is uninformative here: a model that flags nothing is 99.8% accurate. A random ranking scores about the fraud rate, 0.002, and a perfect one scores 1.

Each model was trained five times, with seeds 0 to 4, using the default settings: 20 epochs, batches of 512 rows, Adam at a learning rate of 0.001, a weight decay of 0.001 and no class weight.

| Model | Average precision, mean of 5 seeds | Lowest and highest seed | Frauds caught at probability 0.5, of 96 | False alarms at probability 0.5 |
|---|---|---|---|---|
| Network, hidden layers of 32 and 16 | 0.859 | 0.852 to 0.862 | 78 to 79 | 7 to 15 |
| Linear control, no hidden layer | 0.856 | 0.855 to 0.857 | 50 to 61 | 0 to 2 |

How to read this:

- **Ranking.** The two models rank frauds equally well. A bootstrap over the validation rows puts the 95% interval for one network run at 0.78 to 0.92, and for the difference between the network and the linear control at -0.016 to +0.007. With 96 frauds, the data cannot tell the two apart.
- **At the default cut-off.** The network flags more: it catches about 79 of the 96 frauds with about a dozen false alarms, where the linear control catches about 55 with almost none. That is a different point on the same trade-off, not a better model. Choosing the cut-off from costs is milestone 4.
- **Why a linear model does so well.** The 28 published features are principal components, which are uncorrelated by construction. That is a form in which a linear model is already strong, and there are only 281 frauds to learn anything subtler from.

### What was tried on the way to the default settings

Sixteen settings were compared on the validation part, five seeds each, before the defaults were fixed. The figures are average precision, as the mean over seeds with the lowest and highest seed in brackets.

| Setting | After 10 epochs | After 20 epochs | After 30 epochs |
|---|---|---|---|
| Network, no weight decay | 0.819 (0.794 to 0.846) | 0.786 (0.717 to 0.838) | 0.765 (0.639 to 0.829) |
| Network, weight decay 0.001 (the default) | 0.856 (0.835 to 0.864) | 0.859 (0.852 to 0.862) | 0.857 (0.855 to 0.860) |
| Network, weight decay 0.01 | 0.848 (0.843 to 0.854) | 0.845 (0.841 to 0.848) | 0.845 (0.842 to 0.848) |
| Network, class weight 514 ("balanced"), no weight decay | 0.848 (0.844 to 0.856) | 0.834 (0.827 to 0.841) | 0.793 (0.700 to 0.840) |
| Network of 64 and 32, no weight decay | 0.774 (0.682 to 0.836) | 0.713 (0.652 to 0.780) | 0.683 (0.576 to 0.781) |
| Linear, no weight decay | 0.846 (0.843 to 0.850) | 0.856 (0.855 to 0.857) | 0.859 (0.858 to 0.860) |

Three things this showed:

1. **Without weight decay the network overfits within about 15 epochs.** Its training loss keeps falling while its validation score peaks near epoch 11 and then drops, and the runs spread widely across seeds. A larger network overfits sooner and further.
2. **A small weight decay removes the problem.** The score stops falling and the five seeds agree to within 0.01.
3. **A class weight changes the cut-off more than the ranking.** Weighting each fraud 514 times ranked no better than the default. Compared with the same network without the weight, after 30 epochs, it raised the false alarms at probability 0.5 from between 42 and 70 to between 230 and 1,083.

Because the default settings were chosen by looking at the validation part, the validation figures above are slightly optimistic for those settings. The test part was kept out of every one of these comparisons so that milestone 4 can give a figure that is not.

### Time of day as a feature (exercise 3)

With `--time-of-day` the network is given two more columns, the sine and the cosine of each transaction's position in the 24-hour cycle, which makes 31 features. It was trained five times on 2026-12-25, with seeds 0 to 4 and the default settings otherwise. The figures are for the validation part.

| Model | Average precision, mean of 5 seeds | Lowest and highest seed | Frauds caught at probability 0.5, of 96 | False alarms at probability 0.5 |
|---|---|---|---|---|
| Network, 29 features (the first row of the results table) | 0.859 | 0.852 to 0.862 | 78 to 79 | 7 to 15 |
| Network, 31 features, with the time of day | 0.860 | 0.854 to 0.866 | 79 to 80 | 10 to 13 |

The two columns make no measurable difference. Seed by seed, the change in average precision runs from -0.002 to +0.004, which is smaller than the spread of 0.01 between seeds and far smaller than the bootstrap interval for one run given above. No bootstrap was run for this comparison.

Why they do not help was not investigated. One possible reason, which is a guess and not a finding: the training part covers a single day, so the network sees each time of day only once.

The flag stays off by default, so every other figure in this record is for 29 features.

### Early stopping on the overfitting run (exercise 4)

With `--patience 5`, training ends once five epochs in a row have failed to beat the best validation score so far, and the model keeps the weights of the best epoch. It was tried on 2026-12-26 on the setting that overfits: the network with no weight decay, allowed up to 40 epochs, with seeds 0 to 4. The figures are for the validation part.

| Run | Epochs trained | Average precision, mean of 5 seeds | Lowest and highest seed | Frauds caught at probability 0.5, of 96 | False alarms at probability 0.5 |
|---|---|---|---|---|---|
| No weight decay, all 40 epochs, last epoch kept | 40 | 0.750 | 0.674 to 0.825 | 65 to 79 | 33 to 77 |
| No weight decay, `--patience 5`, best epoch kept | 9 to 23 | 0.827 | 0.791 to 0.852 | 72 to 81 | 10 to 29 |

How to read this:

- **The rule does its job.** Every run stopped between epochs 9 and 23 and kept a model from between epochs 4 and 18. In each of the five seeds that model scores higher than the one left after 40 epochs.
- **The early-stopping figure is optimistic.** The epoch is chosen by its score on the validation part and the same score is then reported, so it is the highest of several scores and not an independent measurement. The 40-epoch figure involves no such choice.
- **It keeps the first peak, which is not always the highest.** In two of the five seeds a later epoch of the 40-epoch run scored slightly higher than the kept one: 0.847 against 0.846, and 0.794 against 0.791. A larger patience would have reached those epochs, at the price of training for longer.
- **Weight decay remains the better guard on this data.** The default setting, with a weight decay of 0.001 and 20 epochs, scores 0.859 and its five seeds agree to within 0.01. Early stopping without weight decay scores 0.827 and its seeds differ by 0.06. Early stopping together with weight decay was not tried.

`--patience` stays off by default, so every other figure in this record comes from a run of a fixed number of epochs.

## Evidence

Command: `python -m pytest -q`, run on 2026-12-26 with Python 3.12.1, NumPy 2.5.5 and PyTorch 2.14.1 (CUDA 12.6 build), with the dataset file present.

Result: 246 passed, with no expected failures and none skipped. `ruff check` and `ruff format --check` report no findings.

Two earlier runs, with the same versions, show the exercises being closed. On 2026-12-24, before either was written, the result was 228 passed and 18 expected failures. On 2026-12-25, after exercise 3, it was 233 passed and 13 expected failures. Those 18 tests, five for exercise 3 and thirteen for exercise 4, now run as ordinary tests and pass.

What the passing tests establish:

- **The download is accepted only on a matching checksum.** A fetched file with other bytes is rejected and removed, an existing file with other bytes is refused, the second host is used when the first fails, serves other bytes or breaks off part way, and an interrupted download leaves nothing behind. These tests use local files and scripted failures in place of the hosts.
- **The loader refuses a file it cannot trust**: other or reordered columns, a missing or infinite value, a label other than 0 or 1, a negative amount or time.
- **The split is by time.** Every part lies strictly before the next, rows in the same second stay together, the parts cover every row once, and the result does not depend on row order.
- **Nothing from later rows reaches training.** Replacing every validation and test feature with a different value leaves the training part and the scaler bit-for-bit unchanged. Training with different validation rows and labels produces bit-for-bit the same weights.
- **Training does not read the test part.** A run in which the test part is replaced by an object that can be counted but raises an error on any other use completes and produces the same weights.
- **Average precision matches its definition.** It equals a slow, direct implementation of the definition on five random cases with tied scores, and hand-worked values on four small cases.
- **The training loop learns and repeats.** On a synthetic problem with 3% positives it reaches an average precision above 0.8 on held-out rows, where a model with no hidden layer stays below 0.4. The same seed reproduces a run exactly.
- **The saved model is the measured model.** Reloading `model.npz` and scoring the validation rows gives exactly the average precision, loss and counts at probability 0.5 written to `metrics.json`. This holds without early stopping, where the last epoch is kept, and with it, where the best epoch is kept.
- **The time-of-day columns place each transaction on the 24-hour circle.** The squares of each row's two values sum to 1. Hours 0, 6, 12 and 18 land on the four quarter points, with the sine in the first column and the cosine in the second. The same time one day later gives the same values, and one minute before and one minute after the start of a day land close together. `build_features` appends exactly these two columns after the other 29.
- **The early-stopping rule gives the expected answer on thirteen hand-written cases.** It stops only when each of the last `patience` scores failed to beat the best score before them. A score equal to that earlier best does not count as an improvement, and training goes on while there are too few scores to compare.
- **The facts in ADR 003 hold for the real file**: its checksum, 284,807 rows, 492 frauds, the time range and ordering, the duplicate counts, and the size and fraud count of each part of the split. These six tests are skipped when the file is absent.

Commands for the results table, run from the repository root on 2026-12-24:

```bash
python -m fraudnet.data.creditcard
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --seed $seed --run-dir runs/network-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --hidden --seed $seed --run-dir runs/linear-seed$seed; done
```

Command for the time-of-day table, run on 2026-12-25:

```bash
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --time-of-day --seed $seed --run-dir runs/time-of-day-seed$seed; done
```

Commands for the early-stopping table, run on 2026-12-26:

```bash
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --weight-decay 0 --epochs 40 --patience 5 --seed $seed --run-dir runs/early-stop-seed$seed; done
for seed in 0 1 2 3 4; do python -m fraudnet.train_engine --weight-decay 0 --epochs 40 --seed $seed --run-dir runs/no-stop-seed$seed; done
```

A run with the default settings takes about five seconds. Counting the epochs alone, a 40-epoch run takes about six seconds and an early-stopped run between one and four. Each run prints its average precision and its counts at probability 0.5; the same figures are in its `metrics.json`.

Also checked by hand: the download function fetched the file from each of the two hosts in turn and verified it against the recorded checksum (2 seconds from the first host, 123 seconds from the second).

What this evidence does not establish:

- **Performance on unseen data in the strict sense.** Validation figures guided the choice of settings. The untouched test part is for that, in milestone 4.
- **That the result would hold on other days.** The file covers two days; see the limits in [ADR 003](adr/003-dataset.md).
- **Anything about cost.** No threshold has been chosen and no cost of a missed fraud or a false alarm has been set. (True when this was written. Milestone 4 assumed a price for each and chose a cut by cost, on 2026-12-27: see the [milestone 4 record](PROGRESS-m4-evaluation.md).)
- **A comparison with gradient-boosted trees or with PyTorch.** Those are milestones 4 and 3.

Two parts of the evidence came from one-off scripts that are not in the repository: the comparison of sixteen settings, and the bootstrap intervals. The comparison can be repeated with the training script's flags (`--weight-decay`, `--pos-weight`, `--hidden`, `--epochs`, `--batch-size`, `--lr`); the bootstrap cannot be repeated without rewriting it.

Two checks of the early-stopping rule were also one-off scripts outside the repository, run on 2026-12-26. First, `should_stop` was compared with a slow, literal implementation of the rule on 200,000 random lists of scores in which equal scores were common: the two agreed every time, and `should_stop` always returned a plain `True` or `False`. Second, in each of the five real early-stopping runs, the kept epoch was the first epoch with the highest validation score, the average precision in `metrics.json` equalled that epoch's score, and the epochs before the stop matched the same epochs of the 40-epoch run exactly.

## Review

An independent reviewer read the code, the tests and ADR 003 in a fresh context, ran the pipeline on the real file, and returned APPROVE with eight findings. None was a wrong result on the real data. Five were tests that would still have passed against a broken implementation, which the reviewer showed by planting bugs in a copy of the code; two were defects outside the normal path; one was a statement in the ADR.

| Finding | Kind | Resolution |
|---|---|---|
| No test failed if training used the test part: the summary's "test part unused" was a constant the test merely read back | Weak test | A run with a test part that raises an error on any use other than counting must complete and give the same weights |
| No test failed if training used the validation rows, or computed the class weight from validation labels | Weak test | Training with different validation rows and labels must give bit-for-bit the same weights and the same class weight |
| The script's early-stopping option had no test: dropping the option, reporting the last epoch while saving the best, or keeping the last of tied epochs all went unnoticed | Weak test | Three tests run the script with a stand-in stopping rule and compare the reloaded model with the summary |
| The counts "at probability 0.5" were only checked to add up, which is true at any cut-off | Weak test | The counts are recomputed from the reloaded model |
| No test covered an interrupted download | Weak test | A test interrupts a transfer part way and requires that nothing is left at the dataset's path |
| A response that broke off part way raised an error the download did not catch, so the second host was never tried | Defect, unlikely with the current hosts | Those errors now lead to the next host; the partial file is removed on any exit, including an interruption |
| The scaler's guard for a constant column missed most non-integer constants: rounding left a tiny positive deviation, and dividing by it turned any other value into an enormous number | Defect, not reachable with this dataset, which has no constant column | Constant columns are detected by comparing their smallest and largest value |
| ADR 003 justified the cut partly by the number of frauds in the test part, which conflicts with "the test part is unused" | Overstated claim | The ADR now justifies the cut by the validation count and states that the test part's rows and frauds were counted, and nothing else |

The two defects were each fixed after a test that failed before the fix and passes after it.

After the fixes, sixteen bugs were planted in a scratch copy of the code, one at a time, and the tests were run against each: the ten the reviewer reported as going unnoticed, the three the fixes address, and three more in the split, the scaler and the early-stopping loop. The tests caught 16 of 16. The ten result runs were then repeated and gave the same figures as before the fixes.

Limits on this evidence:

- The fixes were verified by the tests and the planted-bug run, and were not sent back for a second independent review.
- The planted-bug script was a one-off run outside the repository; it is not part of the test suite.
- The two exercise functions were written after the review and the planted-bug run, so neither covers them. Their evidence is the eighteen tests described under Evidence and, for the early-stopping rule, the two one-off checks described there.
- The reviewer did not read the README, this record or the diagrams, and did not verify the licence wording or the figures for the three datasets that were not chosen.
- Average precision was checked against a direct implementation of its definition, by the tests and separately by the reviewer, and not against scikit-learn, which is not installed. (True when this was written. Milestone 4 added scikit-learn as an optional extra, and `tests/evaluation/test_sklearn_reference.py` now checks average precision against it, to a relative tolerance of 1e-12.)

## Decisions made during implementation

- **The cut-off points of the split are fixed constants, 24 and 36 hours, not fractions of the rows.** The split then never depends on which rows happen to be in the file, and it can be stated in one sentence. The reasoning and the alternative are in [ADR 003](adr/003-dataset.md).
- **The training script does not download.** It stops with the command to run if the file is missing. A training run then never makes a network request, and the download is a separate, deliberate step.
- **Validation loss is reported without a class weight**, whatever weight training used, so that runs with different weights can be compared.
- **Weight decay of 0.001 is a default.** Without it the network overfits within 15 epochs on this data (see Results).
- **No class weight by default.** It did not improve the ranking and it distorts the predicted probabilities, which milestone 4 needs for choosing a cut-off.
- **One random generator per run, used in a fixed order**: first the starting weights, then the shuffling of each epoch. That order is what makes a seed reproduce a run.
- **`.gitignore` now ignores `/data/` and `/runs/` at the top level only.** The earlier pattern `data/` also hid the new `fraudnet.data` package from git and from the linter.
- **The parsed file is not cached.** Reading the 151 MB file takes about 1.3 seconds, which did not justify a second copy that could go stale.

## Open items

| Item | Owner | Where | Status |
|---|---|---|---|
| Exercise 3: write `time_of_day_features` (two columns placing each transaction on the 24-hour circle) | Repository author | `src/fraudnet/data/preprocess.py` | Done on 2026-12-25 |
| Exercise 4: write `should_stop` (the early-stopping rule) | Repository author | `src/fraudnet/training.py` | Done on 2026-12-26 |
| Remove the expected-failure markers once both pass | Repository author | `tests/test_exercises_3_and_4.py` | Done |

No open items remain. Each exercise is switched on by a flag of the training script that stays off by default: `--time-of-day` for exercise 3 and `--patience` for exercise 4. Both have been tried on the real data; see "Time of day as a feature" and "Early stopping on the overfitting run" under Results.

## Next

Milestone 3: the same architecture in PyTorch, checked for parity with the engine on this data, then trained with the tooling a real project needs.
