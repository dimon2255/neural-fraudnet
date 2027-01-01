# Milestone 4: evaluation

Decisions are in [ADR 005](adr/005-evaluation.md), which also holds the plan for the one measurement on the test part. The flow is drawn in [`diagrams/evaluation.md`](diagrams/evaluation.md).

## Status

**Done. Built and measured on the validation part on 2026-12-27; the test part was scored and measured once, on 2026-12-29.** Exercises 7 and 8 were written that day, the last validation pass froze the choices, and the repository's author then gave the word for the one measurement. Its figures are under "The one measurement on the test part" and nowhere else: every other figure in this record is a validation figure. The test part is not to be scored again.

What the test part shows, in short:

- **The network does not beat a single linear layer on rows that no choice was made on.** Average precision is 0.80 for both, against 0.86 on validation. Part of that drop is the lower fraud rate of the test part; the figures are 0.04 below what the rate alone predicted, which is inside their intervals.
- **The trees are behind, and here the interval says so.** They score 0.73, and the interval of their difference from each of the other fifteen models lies wholly above zero. On validation the same comparison was at the edge.
- **The correction of the probabilities carried over; the expectation about it did not.** It lowers every model's loss on the test part. The corrected probabilities were expected to count too many frauds, about 187 where there were 115. For the networks and the linear layer they count too few, between 94 and 102, and for the trees slightly too many, 118 (corrected on 2027-01-01: the sentence said slightly too few, for every model).
- **The expected-cost rule did better than the single cut frozen on validation**, in 13 of the 15 network and linear runs, and its cost was far steadier across seeds. With it every model brings the cost of fraud to a little over a quarter of what doing nothing costs, under the two assumed prices.

What the validation part shows, in short:

- **The network does not beat the simpler models at ranking.** Average precision is 0.859 for the network, 0.856 for a single linear layer and 0.826 for gradient-boosted trees. The first two cannot be told apart. Whether the trees are really behind stays open: the interval that exercise 8 added puts the gap of 0.03 at the edge of what 96 frauds can show.
- **Every model's probabilities are off, and two numbers fitted on validation repair most of it.** The network expects 126 to 134 frauds where there were 96. The linear layer expects 1,587. After the correction the linear layer's loss is the same as the network's.
- **Under the assumed costs, a cut chosen by cost saves a little over half of what fraud would cost unchecked, with any of the models.** Flagging nothing costs 12,396. The best single cut brings that to about 5,850 for the network and the linear layer and 5,515 for the trees.
- **The comparison of costs rests on one or two frauds.** Half of the fraud money in the validation part is in 16 of its 96 frauds, the ones that one network (PyTorch, seed 0) ranks below its 100 highest-scored transactions. The trees' cut catches four of those 16: three of 1.00 each, and one of 571.48, which is the trees' whole advantage in cost (corrected on 2027-01-01: the sentence said that every model ranks the 16 low. The count of four was read from the saved validation scores).

## Phases

| Phase | Content | State |
|---|---|---|
| 1 | Decisions and the plan for the test measurement (ADR 005) | Done |
| 2 | The evaluation code: precision-recall, calibration, cost | Done |
| 3 | Scoring scripts, the evaluation script and the guard on the test part | Done |
| 4 | The tree baseline | Done |
| 5 | Exercises 7 and 8 left as stubs, with their tests | Done |
| 6 | Results on the validation part | Done |
| 7 | Planted bugs and an independent review | Done |
| 8 | The one measurement on the test part | Done on 2026-12-29, after exercises 7 and 8 were written that day |

## Results

All on the validation part: 47,445 transactions from hours 24 to 36, of which 96 are fraud. The machine is the Windows laptop of the earlier milestones (20 processor threads); the versions are Python 3.12.1, NumPy 2.5.5, PyTorch 2.14.1 and scikit-learn 1.10.0. Sixteen models were trained afresh for this record, all with default settings: five seeds each of the network by `train_engine`, the network by `train_torch` and the linear layer by `train_engine --hidden`, and one tree model. Where a row gives a range, it is the lowest and highest of the five seeds.

### The tree baseline and how its settings were chosen

scikit-learn's `HistGradientBoostingClassifier` does not work on this data as it comes. With its defaults and its own early stopping switched off it scored 0.446, and the validation loss was 22.6 where the network's is 0.004: it had become certain, and wrong, about half of the frauds. [ADR 005](adr/005-evaluation.md) has the measurements.

The settings were therefore searched, on the validation part, which is how the network's settings were chosen in milestone 2. The rule for choosing was set before the search ran: of the settings within 0.01 of the best average precision, take the one that changes the fewest of the library's defaults. A difference of 0.01 is well inside what 96 frauds can resolve, so picking the single best of 54 would mostly be picking noise.

54 settings were tried: three learning rates, three numbers of trees, three strengths of the penalty on leaf values (`l2_regularization`), and two tree sizes. Validation average precision of each:

| Learning rate | Trees | No penalty, 7 leaves | No penalty, 31 leaves | Penalty 1, 7 leaves | Penalty 1, 31 leaves | Penalty 10, 7 leaves | Penalty 10, 31 leaves |
|---|---|---|---|---|---|---|---|
| 0.02 | 100 | 0.740 | 0.801 | 0.761 | 0.782 | 0.774 | 0.785 |
| 0.02 | 200 | 0.752 | 0.810 | 0.769 | 0.798 | 0.774 | 0.793 |
| 0.02 | 400 | 0.797 | 0.818 | 0.784 | 0.799 | 0.788 | 0.790 |
| 0.05 | 100 | 0.653 * | 0.649 * | 0.769 | 0.799 | 0.781 | 0.794 |
| 0.05 | 200 | 0.438 * | 0.530 * | 0.788 | 0.811 | 0.794 | 0.792 |
| 0.05 | 400 | 0.419 * | 0.396 * | 0.802 | 0.817 | 0.790 | 0.799 |
| 0.1 | 100 | 0.265 * | 0.446 * | 0.792 | **0.826** | 0.796 | 0.793 |
| 0.1 | 200 | 0.150 * | 0.027 * | 0.803 | 0.832 | 0.792 | 0.802 |
| 0.1 | 400 | 0.223 * | 0.027 * | 0.814 | 0.835 | 0.791 | 0.805 |

\* Broken: the validation loss is above 0.2, where every other setting is between 0.0035 and 0.0051.

- **Twelve of the 54 are broken, and all twelve have no penalty.** With a penalty of 1 or 10, none is.
- **Three are within 0.01 of the best** (0.835): a learning rate of 0.1, a penalty of 1 and 31 leaves, with 100, 200 or 400 trees. The rule picks 100 trees, which is the library's defaults with one setting changed. (Corrected on 2027-01-01: two settings are changed. Early stopping is also switched off, where the library's default would switch it on for this many training rows.) That is the setting in bold, and it is the default of `train_trees`.
- **Nothing in this training is random.** Two runs gave the same score for every validation row, and here also the same model file, byte for byte. The review found that the file's bytes do change with the number of processor threads, while the scores do not.
- **Scaling makes no difference to it.** Trained on unscaled features, the model gave the same scores to the last digit.

### Ranking

| Model | Validation average precision | Lowest to highest seed | Difference from the trees |
|---|---|---|---|
| Network, by the engine | 0.859 | 0.852 to 0.862 | +0.033 |
| Network, by PyTorch | 0.857 | 0.855 to 0.859 | +0.031 |
| Linear layer | 0.856 | 0.855 to 0.857 | +0.030 |
| Gradient-boosted trees | 0.826 | One model | |

A random ranking scores about 0.002.

- **The network and the linear layer cannot be told apart**, as in milestones 2 and 3. The fresh runs reproduce the earlier figures.
- **The trees are 0.03 behind all three.** [ADR 003](adr/003-dataset.md) says differences of a few hundredths are within the noise of 96 frauds, and nothing measured here says otherwise. The spread between seeds does not answer the question, because the tree model has no seed. A paired interval on the same rows does, and it was added on 2026-12-29: see "Intervals from the bootstrap" below.

### Calibration

If a model's probabilities are honest, they add up to about the number of frauds. There were 96.

| Model | Frauds expected, as scored | Loss, as scored | Loss, corrected | Slope | Intercept |
|---|---|---|---|---|---|
| Network, by the engine | 126 (119 to 141) | 0.00373 | 0.00315 | 1.33 | +0.47 |
| Network, by PyTorch | 134 (120 to 151) | 0.00392 | 0.00328 | 1.33 | +0.34 |
| Linear layer | 1,587 (1,583 to 1,596) | 0.03450 | 0.00320 | 3.51 | +3.79 |
| Gradient-boosted trees | 93.5 | 0.00439 | 0.00359 | 0.62 | −1.46 |

The correction is Platt scaling: corrected logit = slope × logit + intercept, fitted on the validation part. After it, the expected frauds are 96.0 for every model. That is no achievement: the fit makes it so on the rows it is fitted on. The test part will say what the correction is worth. (It did, on 2026-12-29: see "The one measurement on the test part" below.)

- **The network sees a third too many frauds.** The table below shows where: in the three lowest bands its probabilities are five to eight times too high, and it never gives any transaction more than 0.9.
- **The linear layer's probabilities are useless as they come, and its ranking is as good as the network's.** It expects 16 times the frauds there were. Two numbers repair it: its corrected loss, 0.00320, is the network's. Ranking and calibration are different properties, and this is the clearest case of it in the project.
- **The reason is that the linear layer has not finished training, and not the weight penalty.** Its output bias ended at −3.42, where a model that gave every row the training fraud rate would need −6.24. Trained for 100 epochs instead of 20, the bias reached −5.16 and the expected frauds fell from 1,587 to 340, with average precision unchanged at 0.857. Without the weight penalty, at 20 epochs, the figure was still 1,525. These three runs used seed 0.
- **The trees have the total right and the individual probabilities wrong.** A slope of 0.62 means overconfidence at both ends. Of the 78 transactions it gave more than 0.9, on average 0.995, 14 were genuine. Of the 46,908 it gave less than 0.001, nine were frauds, where its probabilities expected fewer than two.

The reliability table of one network (PyTorch, seed 0), before and after the correction:

| Probability | Rows, as scored | Frauds | Mean probability | Fraud rate | Rows, corrected | Frauds | Mean probability | Fraud rate |
|---|---|---|---|---|---|---|---|---|
| Below 0.001 | 32,866 | 2 | 0.0005 | 0.0001 | 45,676 | 9 | 0.0001 | 0.0002 |
| 0.001 to 0.01 | 13,528 | 7 | 0.0025 | 0.0005 | 1,432 | 0 | 0.0030 | 0 |
| 0.01 to 0.1 | 904 | 4 | 0.024 | 0.004 | 213 | 4 | 0.026 | 0.019 |
| 0.1 to 0.5 | 56 | 4 | 0.23 | 0.07 | 33 | 4 | 0.26 | 0.12 |
| 0.5 to 0.9 | 91 | 79 | 0.73 | 0.87 | 53 | 41 | 0.71 | 0.77 |
| 0.9 and above | 0 | 0 | | | 38 | 38 | 0.93 | 1.00 |

With so few frauds in the middle bands the table is rough: four frauds in 33 rows is a rate of 0.12, and one fraud more would make it 0.15.

### Decisions and their cost

The costs are assumptions, stated in [ADR 005](adr/005-evaluation.md): 10 for a genuine transaction that is flagged, and the amount plus 20 for a fraud that is not. The file does not name its currency. The 96 validation frauds add up to 10,475.63, so **flagging nothing costs 12,395.63**.

| Model | Flag at probability 0.5 | Cheapest single cut | Expected-cost rule |
|---|---|---|---|
| Network, by the engine | 5,869 (5,859 to 5,889) | 5,847 (5,839 to 5,859) | 5,925 (5,458 to 6,119) |
| Network, by PyTorch | 6,294 (5,859 to 7,049) | 5,859 (5,839 to 5,889) | 5,686 (5,458 to 5,989) |
| Linear layer | 8,197 (7,701 to 8,669) | 5,848 (all five seeds) | 5,882 (5,858 to 5,898) |
| Gradient-boosted trees | 6,384 | 5,515 | 5,872 |

What stands behind those totals:

| Model | Rule | Frauds caught, of 96 | False alarms |
|---|---|---|---|
| Network, by the engine | Probability 0.5 | 78 to 79 | 7 to 15 |
| | Cheapest cut, at a probability of 0.15 to 0.57 | 79 to 81 | 10 to 16 |
| | Expected-cost rule | 79 to 81 | 21 to 40 |
| Network, by PyTorch | Probability 0.5 | 68 to 79 | 4 to 13 |
| | Cheapest cut, at 0.26 to 0.56 | 79 | 10 to 15 |
| | Expected-cost rule | 79 to 81 | 23 to 42 |
| Linear layer | Probability 0.5 | 50 to 61 | 0 to 2 |
| | Cheapest cut, at 0.18 to 0.26 | 80 | 13 |
| | Expected-cost rule | 80 | 14 to 18 |
| Gradient-boosted trees | Probability 0.5 | 73 | 18 |
| | Cheapest cut, at 0.02 | 84 | 45 |
| | Expected-cost rule | 72 | 31 |

- **With a cut chosen by cost, the linear layer is as good as the network.** At a probability of 0.5 it looks far worse, 8,197 against 5,869, because its probabilities are off and 0.5 is the wrong place to cut them. Chosen by cost, its cut moves to about 0.2 and the difference is gone. A fixed cut of 0.5 compares calibrations as much as models.
- **For the network, choosing the cut by cost changes little.** Its cheapest cut is close to 0.5 already, and the cost curve is flat there: the cut that flags its 89 highest-scored transactions costs 5,839, the one that flags 91 costs 5,859, and the one that flags 120 costs 6,026 (PyTorch, seed 0).
- **The expected-cost rule is not reliably cheaper than a single cut.** It is cheaper in three of the five PyTorch seeds and dearer in four of the five engine seeds. It raises two to three times the false alarms, because it flags large payments on thin evidence, and whether that pays depends on whether one particular fraud is among them.
- **The trees are the cheapest, by one fraud.** The model's cheapest cut flags 129 transactions, and the 129th is a fraud of 571.48. The network ranks that fraud 225th. Catching it is worth 591.48, and that is the difference between the trees and the network in this table, less the false alarms on the way down.

### Where the money is

The totals above are less about how many frauds are caught than about which. For the PyTorch network with seed 0:

| | Frauds | Their amounts add up to |
|---|---|---|
| Ranked among the network's 100 highest-scored transactions | 80 | 5,076.42 |
| Ranked lower | 16 | 5,399.21 |

**Half the fraud money is in 16 frauds, and they are the ones the network cannot see.** The five largest frauds in the validation part:

| Amount | Rank given by the network, of 47,445 | Rank given by the trees |
|---|---|---|
| 2,125.87 | 24,767 | 2,250 |
| 829.41 | 10,608 | 339 |
| 720.80 | 14,230 | 881 |
| 635.10 | 9,170 | 8,614 |
| 600.73 | 83 | 3 |

Four of the five are thousands of places down the network's ranking. No cut reaches them at a price worth paying: flagging the network's 1,000 highest-scored transactions catches 87 frauds and costs 14,115, more than flagging nothing. The trees rank three of the four far higher, though still not high enough for a cut to reach.

This is why every model's cost settles near the same figure, and why the comparison between models and between rules turns on single frauds. It also bounds what any cut can do here. The models find the frauds that look like fraud, and on this data those are mostly small ones.

### The area under the ROC curve (exercise 7)

`roc_auc` was written by the repository's author on 2026-12-29. These are its figures on the validation part, beside the average precision from the Ranking table:

| Model | Validation area under the ROC curve | Lowest to highest seed | Validation average precision |
|---|---|---|---|
| Network, by the engine | 0.974 | 0.968 to 0.978 | 0.859 |
| Network, by PyTorch | 0.971 | 0.966 to 0.976 | 0.857 |
| Linear layer | 0.974 | 0.970 to 0.978 | 0.856 |
| Gradient-boosted trees | 0.991 | One model | 0.826 |

A random ranking scores 0.5 on the area and about 0.002 on average precision.

- **The two measures put the models in opposite orders.** The trees have the highest area and the lowest average precision.
- **The area is decided by the frauds ranked lowest, and average precision by the top of the ranking.** For the PyTorch network with seed 0, 60 of the 96 frauds have no genuine row above them. A genuine row outscores a fraud in 135,230 of its 4.5 million pairs (a tie counted as half), and the ten lowest-ranked frauds account for 99.6% of those. The tree model has only 30 frauds with no genuine row above them, which is what its lower average precision shows, but it loses 40,421 pairs in all: its lowest-ranked fraud has 13,170 genuine rows above it, where the network's has 47,217 of the 47,349.
- **Average precision barely sees that difference.** When a fraud moves from place 24,767 to place 2,250, as the largest one does between the network and the trees, the precision at either place is close to zero.
- **Which measure to believe depends on the use.** A model that is used by flagging its highest-scored transactions is described by average precision, and that stays this project's main score. The area is reported beside it and decides nothing here.

How the table was made: `roc_auc` was called on the labels and logits of each run's `scores-validation.npz`, which is the call that `evaluate --roc-auc` makes. No file in a run folder was written for this table; the `evaluation.json` files hold the area since the last validation pass, later the same day. Over the sixteen runs the largest difference from scikit-learn's `roc_auc_score` was 1.1e-16. The counts of pairs are for one network run and the tree model; the other runs were not counted that way. Whether the trees' higher area is more than the noise of 96 frauds was not tested.

### Intervals from the bootstrap (exercise 8)

`bootstrap_interval` was written by the repository's author on 2026-12-29. These are 95% intervals on the validation part, each from 1,000 resamples. For the three models with five seeds every figure is the mean over the seeds, the ends of the intervals included.

| Model | Validation average precision | 95% interval | Ahead of the trees by | 95% interval of that difference | Runs whose interval lies wholly above zero |
|---|---|---|---|---|---|
| Network, by the engine | 0.859 | 0.791 to 0.918 | 0.033 | 0.002 to 0.069 | 4 of 5 |
| Network, by PyTorch | 0.857 | 0.789 to 0.917 | 0.031 | −0.001 to 0.068 | 2 of 5 |
| Linear layer | 0.856 | 0.789 to 0.916 | 0.030 | −0.003 to 0.068 | 0 of 5 |
| Gradient-boosted trees | 0.826 | 0.753 to 0.892 | | | |

- **One score is known to about 0.065 either way.** Every interval is between 0.12 and 0.14 wide. The third decimal that this record quotes everywhere says how these rows were ranked, and nothing about other rows.
- **The gap to the trees is at the edge of what these rows can show.** Over the fifteen runs the lower end of the difference's interval runs from −0.007 to +0.007: above zero in six runs and below it in nine. The data lean towards the trees being behind by about 0.03 and cannot rule out that there is no gap. That is the answer to the question the Ranking section left open, and it is not a yes.
- **Measuring both models on the same resampled rows is what makes the question answerable at all.** Read separately, the trees' interval and a network's overlap over most of their length. The interval of the difference is about 0.07 wide, half as wide as either, because most of what moves a score from one sample to the next moves both models together.
- **What the intervals leave out.** They resample these 47,445 rows, so they say nothing about another day. Each is for one trained model, so the spread between seeds comes on top; the tree model has no seed.

How the table was made: `bootstrap_interval` was called on each run's `scores-validation.npz` the way `evaluation/report.py` calls it. One generator from seed 0 gave 1,000 resamples for the model's own average precision and then 1,000 for its difference from the trees, both models being measured on the same sample. The sixteen runs took about three minutes. No file in a run folder was written for this table. The last validation pass, later the same day, makes the same calls with the same default seed and wrote the intervals to the `evaluation.json` files: they agree with the ones here to within 1e-12 in all sixteen runs.

### What is expected of the test part

Written before the test part is scored, so that the result can be held against it.

1. **Average precision will be lower for every model.** The test part has 115 frauds in 92,576 rows, a rate of 0.124% against 0.202% in validation, and average precision falls with the fraud rate. If nothing but the rate changed, the figures would be about 0.842 for the network, 0.840 for the linear layer and 0.789 for the trees. That was computed from the validation scores by giving each fraud the weight that produces the test part's rate. A test figure near those means the models carried over; one clearly below means something else changed between the two half-days.
2. **The network and the linear layer will again be within noise of each other.** No expectation is stated for the trees.
3. **The corrected probabilities will count too many frauds.** The correction was fitted where fraud was 1.6 times as common. If the scores spread as they do in validation, they would add up to about 187 on the test part's rows, where there are 115 frauds.
4. **The cut chosen on validation will not be the cheapest cut on the test part**, and which of the two decision rules is cheaper will again be decided by one or two large frauds.

### The one measurement on the test part

Made on 2026-12-29, on the word of the repository's author, in the order [ADR 005](adr/005-evaluation.md) lays down. These are the only test figures in this record. No model, setting or cut was changed after they were seen.

What was done, in order:

1. **The last validation pass.** The sixteen runs were evaluated once more with `--roc-auc --bootstrap 1000 --baseline runs/m4/trees`. In every run the two calibration numbers, the cut and the two costs came out exactly as they were, and every earlier validation figure with them. The pass added the area under the ROC curve and the intervals.
2. **The scoring.** Each run was scored with `--part test`, one at a time. The log beside the dataset file holds sixteen entries, one for each model and none twice.
3. **The measurement.** `python -m fraudnet.evaluate ... --test` was run once. It took the choices and the settings from each run's `evaluation.json` and wrote `evaluation-test.json`.

The test part has 92,576 rows and 115 frauds, a rate of 0.124%. The frauds add up to 16,413.23, so flagging nothing costs 18,713.23 under the assumed fee.

**Ranking.**

| Model | Test average precision | Lowest to highest seed | 95% interval | Validation, for comparison | Ahead of the trees by | 95% interval of that difference | Test area under the ROC curve |
|---|---|---|---|---|---|---|---|
| Network, by the engine | 0.801 | 0.800 to 0.805 | 0.729 to 0.864 | 0.859 | 0.069 | 0.032 to 0.117 | 0.975 |
| Network, by PyTorch | 0.798 | 0.795 to 0.800 | 0.725 to 0.862 | 0.857 | 0.066 | 0.028 to 0.113 | 0.973 |
| Linear layer | 0.800 | 0.794 to 0.802 | 0.727 to 0.865 | 0.856 | 0.068 | 0.035 to 0.114 | 0.976 |
| Gradient-boosted trees | 0.732 | One model | 0.647 to 0.809 | 0.826 | | | 0.973 |

The intervals are from 1,000 resamples with seed 0. For the three models with seeds the figures are means over the seeds, the ends of the intervals included. A random ranking scores about 0.001 on average precision here.

**Decisions and their cost**, under the two assumed prices. Each cell gives frauds caught of the 115, false alarms, and the cost with its lowest and highest seed.

| Model | Flag at a probability of 0.5 | The cut frozen on validation | The expected-cost rule |
|---|---|---|---|
| Network, by the engine | 78 caught, 0 alarms, 6,224 (5,316 to 7,085) | 79 caught, 2 alarms, 6,170 (4,681 to 7,548) | 85 caught, 22 alarms, 4,695 (4,208 to 4,872) |
| Network, by PyTorch | 76 caught, 0 alarms, 6,681 (5,000 to 8,998) | 78 caught, 1 alarm, 6,233 (4,743 to 8,973) | 85 caught, 26 alarms, 4,890 (4,772 to 4,962) |
| Linear layer | 35 caught, 0 alarms, 15,217 (12,766 to 18,231) | 78 caught, 0 alarms, 6,611 (6,492 to 7,086) | 83 caught, 6 alarms, 4,775 (4,751 to 4,831) |
| Gradient-boosted trees | 80 caught, 14 alarms, 6,750 | 89 caught, 34 alarms, 4,877 | 82 caught, 24 alarms, 5,205 |
| Flagging nothing | 0 caught, 0 alarms, 18,713 | | |

The counts are means over the seeds, rounded to whole frauds and alarms.

**Calibration**, before and after the correction frozen on validation. There were 115 frauds.

| Model | Frauds its probabilities add up to, as scored | After the correction | Loss as scored | Loss after the correction |
|---|---|---|---|---|
| Network, by the engine | 161 | 95.7 | 0.00318 | 0.00254 |
| Network, by PyTorch | 178 | 97.7 | 0.00332 | 0.00261 |
| Linear layer | 3,024 | 95.9 | 0.03459 | 0.00287 |
| Gradient-boosted trees | 101 | 117.8 | 0.00362 | 0.00304 |

**The four expectations, held against the result.**

1. **Lower average precision for every model: it is lower, and by more than the fraud rate alone predicted.** The networks and the linear layer score 0.80 where 0.84 was expected, and the trees 0.73 where 0.79 was expected. Each expected figure lies inside its model's 95% interval, so this measurement does not show that something besides the rate changed between the two half-days, and it does not show that nothing did. All sixteen models fall short in the same direction, but they were measured on the same rows, which makes that one piece of evidence and not sixteen.
2. **The network and the linear layer within noise of each other: yes.** They score 0.801, 0.798 and 0.800. For the trees no expectation was stated. They are behind by 0.066 to 0.069, and the interval of that difference lies wholly above zero in all fifteen runs, with lower ends from 0.025 to 0.037. On validation the same comparison sat at the edge. On the test part the trees rank worse than the other models by more than a resampling of these rows explains.
3. **Corrected probabilities that count too many frauds, about 187: wrong.** They add up to between 94 and 102 for the networks and the linear layer, which is too few and not too many, and to 118 for the trees. The expectation assumed that the scores would spread over the test rows as they do over the validation rows. They do not. The engine's network gives the 92,576 test rows probabilities that add up to 161 as scored, where the 47,445 validation rows got 126: about two thirds as much per row. The correction itself carried over: it lowers the loss of every model on the test part.
4. **A frozen cut that is not the cheapest cut on the test part: true for fifteen models of sixteen.** For the tree model the cut frozen on validation is also the cheapest one on the test part. For the others it costs between 10 and 3,960 more than the cheapest cut would have, about 1,400 on average for the networks and 1,900 for the linear layer. On the second half of the expectation: the expected-cost rule was cheaper than the frozen cut in 13 of the 15 network and linear runs, and dearer for the trees. Its cost is steady across seeds, from 4,208 to 4,962, where the frozen cut's runs from 4,681 to 8,973 for a difference of a few frauds caught. That swing is what a few large frauds near the cut would produce. Which frauds they were was not looked up.

For the fourth point the cheapest cut on the test part was computed from the saved test scores, outside `evaluate --test`. It was written to no file and nothing was chosen with it. Reading saved scores is not a scoring, so the log has no entry for it.

**What the measurement adds to the validation results.**

- **The main finding holds where no choice was made.** A network of two hidden layers and a single linear layer rank the frauds equally well on this data.
- **Validation flattered the models, as it was bound to.** Average precision is about 0.06 lower on the test part for the networks and the linear layer and 0.09 lower for the trees. The lower fraud rate accounts for 0.02 to 0.04 of that by the estimate written down beforehand.
- **The two measures of ranking do not disagree on the test part.** On validation the trees had the highest area under the ROC curve and the lowest average precision. Here the four areas lie within 0.003 of each other and the trees are not ahead.
- **Cutting at 0.5 is where an uncorrected model is punished.** The linear layer catches 35 of the 115 frauds there and costs four fifths of doing nothing. With a cut or a rule made from costs it costs about the same as the network.
- **Under the assumed prices, the expected-cost rule costs a little over a quarter of doing nothing with every model**, between 4,695 and 5,205 of 18,713. On validation the rule and the single cut were level, at a little under half.

**What happens now.** As ADR 005 says: no model, setting or cut is changed in response to these figures, and the test part is not scored again. Anything measured on it later would be a further opening, which the log would count and the record that reports it would have to say.

## Evidence

Run on 2026-12-27.

```
python -m pytest -q         707 passed, 48 xfailed in 25 seconds
ruff check                  All checks passed!
ruff format --check         88 files already formatted
```

The 48 expected failures are the tests of exercises 7 and 8. Before this milestone the suite had 427 tests. The 280 new passing ones are 176 for the evaluation code, 25 for scoring and the guard on the test part, 44 for the evaluation script, 24 for the tree baseline, 8 for scoring a PyTorch run, 2 more import rules and 1 for the amounts in the split.

Run again on 2026-12-29, after exercise 7 was written and its markers were removed:

```
python -m pytest -q         737 passed, 18 xfailed in 108 seconds
ruff check                  All checks passed!
ruff format --check         88 files already formatted
```

The 30 tests of exercise 7 have moved from expected failures to passes, and the 18 that are left are the tests of exercise 8. Whether other jobs were using the machine during that run was not checked. The run without PyTorch, scikit-learn and SciPy was not repeated, and neither were the planted bugs or the review below, which describe the code as it was on 2026-12-27.

Run once more on 2026-12-29, after exercise 8 was written and its markers were removed:

```
python -m pytest -q         755 passed in 36 seconds
ruff check                  All checks passed!
ruff format --check         88 files already formatted
```

The 18 tests of exercise 8 have moved to passes as well. No expected failure is left, and no test file carries an `xfail` marker any more. Again the run without PyTorch, scikit-learn and SciPy, the planted bugs and the review were not repeated.

The last validation pass, the scoring of the test part and the test measurement were run on 2026-12-29, from the repository root, at commit `be574e6` with nothing uncommitted:

```
python -m fraudnet.evaluate runs/m4/trees runs/m4/engine-seed0 ... runs/m4/linear-seed4 \
       --roc-auc --bootstrap 1000 --baseline runs/m4/trees               174 seconds
python -m fraudnet.score_trees  --run-dir runs/m4/trees --part test
python -m fraudnet.score_engine --run-dir runs/m4/engine-seedS --part test       S = 0 to 4; the same for linear-seedS
python -m fraudnet.score_torch  --run-dir runs/m4/torch-seedS --part test        33 seconds for the sixteen
python -m fraudnet.evaluate runs/m4/trees runs/m4/engine-seed0 ... runs/m4/linear-seed4 --test      416 seconds
```

Checked before the scoring: there was no log beside the dataset file and no test scores anywhere under `runs/`, and in each of the sixteen run folders the model file, the validation scores and `evaluation.json` named the same model. Checked after the last validation pass and before the scoring: each run's choices were identical to the ones written on 2026-12-27.

After the scoring, `data/creditcard.csv.test-openings.jsonl` holds sixteen entries, written between 18:44:09 and 18:44:48 UTC, all for the dataset file whose SHA-256 begins `76274b691b16`. `/data/` and `/runs/` are not in git, so this table is the copy of the log that travels with the repository. A model is named by the first twelve characters of the SHA-256 of its file.

| Entry | Run | Kind | Model |
|---|---|---|---|
| 1 | `runs/m4/trees` | trees | `a3c66eb1e244` |
| 2 | `runs/m4/engine-seed0` | engine | `3bc8b227d0d3` |
| 3 | `runs/m4/engine-seed1` | engine | `73e1b95fba62` |
| 4 | `runs/m4/engine-seed2` | engine | `603c39b58d0b` |
| 5 | `runs/m4/engine-seed3` | engine | `40c98fc0bb91` |
| 6 | `runs/m4/engine-seed4` | engine | `5d86ed3b1ae8` |
| 7 | `runs/m4/torch-seed0` | pytorch | `4c88c34bb80e` |
| 8 | `runs/m4/torch-seed1` | pytorch | `1e17bb20d4b8` |
| 9 | `runs/m4/torch-seed2` | pytorch | `e448e1fae010` |
| 10 | `runs/m4/torch-seed3` | pytorch | `ce2cf1fa7304` |
| 11 | `runs/m4/torch-seed4` | pytorch | `627d62abb4ec` |
| 12 | `runs/m4/linear-seed0` | engine | `7db4074d5f26` |
| 13 | `runs/m4/linear-seed1` | engine | `1d3bbbd87b57` |
| 14 | `runs/m4/linear-seed2` | engine | `27bc7106bc05` |
| 15 | `runs/m4/linear-seed3` | engine | `d5efd963fcb5` |
| 16 | `runs/m4/linear-seed4` | engine | `bd62762fc098` |

On the idle machine the whole suite took 29 and 25 seconds in two runs. Two runs made while other jobs were using the machine took 83 and 84 seconds.

With PyTorch, scikit-learn and SciPy made unavailable, as in the first CI job, which installs none of them, the suite gave 454 passed, 19 skipped and 39 expected failures. The 19 skipped are the ten test files that need one of those libraries and nine tests of the exercises that compare with scikit-learn.

The suite also ran on GitHub's servers when the pull request for this milestone was opened, on 2026-12-27, with Python 3.12.16, NumPy 2.5.5, PyTorch 2.16.0 in its CPU build and scikit-learn 1.10.0. That was the first run of this milestone's code on Linux. It was not a run against another scikit-learn: CI installed the version the laptop has.

| Job | Result | Skipped, and why |
|---|---|---|
| Lint, and tests with NumPy alone | `ruff check` and `ruff format --check` without findings; 448 passed, 39 expected failures | 25: the 10 test files that need PyTorch or scikit-learn, 9 tests of the exercises that compare with scikit-learn, and 6 tests that need the dataset file |
| Tests with PyTorch and scikit-learn | 694 passed, 48 expected failures | 13: 7 tests that need the dataset file, and 6 that need a graphics processor |

The CI log gives only the counts. The reasons are worked out from the skip conditions in the tests and from the local run without the libraries, and they add up to the counts exactly. That leaves no skip for the test that needs a second name for the dataset file, so it ran there, with a symbolic link where the laptop uses a short Windows name.

The commands behind the results, each run from the repository root:

```
python -m fraudnet.train_engine --seed S --run-dir runs/m4/engine-seedS              S = 0 to 4
python -m fraudnet.train_engine --seed S --hidden --run-dir runs/m4/linear-seedS
python -m fraudnet.train_torch  --seed S --run-dir runs/m4/torch-seedS
python -m fraudnet.train_trees  --run-dir runs/m4/trees
python -m fraudnet.score_engine --run-dir runs/m4/engine-seedS                       and score_torch, score_trees
python -m fraudnet.evaluate runs/m4/trees runs/m4/engine-seed0 ... --baseline runs/m4/trees
```

Whole-command times on this machine, each measured twice: `train_trees` 3.0 seconds, of which the fitting is 1.3; `score_engine` 1.3; `score_torch` 2.6; `score_trees` 2.2; `evaluate` on one run 0.2.

**What the tests establish**

- **The measures are right, by two routes.** Each has hand-worked cases, and where scikit-learn has the same measure the two agree: the precision-recall curve point for point, average precision and the loss to 12 digits, the reliability table band for band, and the two calibration numbers against an unpenalised logistic regression to four digits, with ours at least as low on the loss.
- **The calibration fit finds the minimum**, including on scores as extreme as a tree model's (logits of plus and minus 40), on scores that separate the classes perfectly, and on scores that are all the same.
- **No cut is cheaper than the one returned.** For 12 combinations of costs and ties the cheapest cut is compared with every cut tried one by one.
- **Nothing is chosen on the test part.** `choose` refuses any part but validation. `measure`, given test scores on which another cut would be cheaper and another calibration would fit, reports the frozen ones. The evaluation script's `--test` refuses every other flag.
- **The test part cannot be scored before the choices are made**, nor when the choices belong to an earlier model in the same folder, nor through any dataset path but the one the run recorded when it was trained. In each case the refusal comes before a row is read and before anything is logged, which is checked with a test part that fails when touched.
- **Every scoring of the test part is logged, and logged first.** A scoring that fails while reading the rows is on record all the same. The entry is written beside the recorded dataset path, also when the file was named by a link or by its short Windows name.
- **The choices of a model cannot be made again once its test part is scored**: not in the folder it was scored from, not in a second folder that holds the same model, and not after the model was replaced and trained again. A run whose dataset file is not found, so that the log cannot be checked, is refused as well, including when the command is run from another folder than the one the run was trained from.
- **The printed report shows the figures that were written**, each under its own name and in its stated column.
- **Scoring one part does not read the other**, in all three scoring scripts, and training the trees does not read the test part.
- **Stale files are refused**: scores of a model that has since been trained again, an evaluation of another model, a baseline that changed between the validation and the test measurement.
- **scikit-learn is imported by the two tree scripts only, and the evaluation code imports nothing of the project but `fraudnet.metrics`.**
- **A tree model file is opened only if its bytes are the ones the run recorded**, checked with a loader that fails if it is called.

**What they do not establish**

- **Anything about the test part.** No test and no command in this record has read its rows. (True when this was written, on 2026-12-27. Sixteen models were each scored on those rows once, on 2026-12-29: see "The one measurement on the test part" above.)
- **That the guard cannot be got around.** It guards the documented commands. Deleting both `scores-test.npz` and the log unfreezes the choices, and deleting the log hides a scoring. A model trained on a copy of the dataset file under another name has the copy's log. ADR 005 lists these limits.
- **Agreement with scikit-learn on another version.** The comparison ran against 1.10.0 here, and CI installed the same version. The `trees` extra allows scikit-learn from 1.3, and the branch of the reference test written for the older `LogisticRegression` interface has never run.
- **That the cost assumptions are reasonable.** They are two round numbers.
- **The tree model on another machine.** That its training is repeatable was measured here, with one build of scikit-learn and 20 threads.

**Not checked**

- The new commands on the real data on a machine without a graphics processor, or on Linux or macOS. CI ran the tests on Linux, and it has no dataset.
- Python versions other than 3.12.

## Planted bugs

The suite passing says little unless it would fail on broken code. To check that, one bug at a time was planted in a scratch copy of `src/` and `tests/`, and the tests of this milestone were run against the copy. A bug counts as caught when the run fails. The repository itself was never changed for this.

| What was planted | Number | Caught |
|---|---|---|
| Bugs in the code of this milestone | 198 | 198 |
| Wrong solutions of exercise 7, judged by its tests alone | 11 | 11 |
| Wrong solutions of exercise 8, judged by its tests alone | 19 | 19 |

- **All 228 were caught on the code as it now stands.** A single run planted the whole list and caught 225. The other three no longer matched the source, because the last fix had changed the line they replace; rewritten for the new line, they were caught too.
- **The list grew with the reviews.** The first run, before any review, planted 200 and caught 199; the one left over had not matched the formatted source, and was caught once it did. 19 were added from the first review's findings and 9 from the second's.
- **One planted bug found a gap.** Printing the log's path under the wrong name passed every test when it was first planted. An assertion was added, and the bug is now caught.
- **The wrong solutions of the exercises are planted on top of correct ones** that are kept outside the repository, so that the exercises stay unwritten here. Against those correct solutions all 48 exercise tests pass.

What this does not show: that the list is complete. It holds the mistakes that came to mind, and the two reviewers' own lists, described below, found eleven that it had missed.

## Review

Two reviewers, each started in a fresh context without the reasoning behind the code, were given the changes and asked for defects of correctness and gaps against the stated rules only. The first returned REQUEST_CHANGES with eight findings. The second confirmed the eight fixes, found a further gap, confirmed the fix of that in a second pass, and ended on APPROVE with two low findings.

| # | Severity | Finding | What was done |
|---|---|---|---|
| 1 | Blocker | The choices made on validation could be made again after a model's test result was known. The lock looked only for test scores in the same run folder, and training repeats exactly from a seed: the same model could be made in a second folder, or come back to its folder after another model had replaced it. | The evaluation script also refuses when the log beside the dataset file lists the model. Three tests. |
| 2 | Medium | This record and ADR 005 gave the validation loss of the tree model with default settings as 1.40. It is 22.6. | Corrected. The wrong figure came from a one-off script that clipped the probabilities before taking the loss. |
| 3 | Medium | No test guarded the starting point of the calibration fit. Started from "change nothing", the fit fails on extreme scores, and every test still passed. | A test with logits of exactly plus and minus 40. |
| 4 | Low | The printed report was almost untested. | Tests that read the printed rows and compare each figure with the one written to `evaluation.json`. |
| 5 | Low | Three boundaries were untested: a logit of exactly 0 at the 0.5 cut, the cut that flags nothing, and the entry number printed when the test part is scored. | A test for each. |
| 6 | Low | The log is found by the dataset file's path, not by its content. | Each entry records the SHA-256 of the dataset file. The limit that remains is stated in ADR 005. |
| 7 | Low | Rounding in the running totals could flip the rule "the highest cut among those tied for cheapest". | Costs within a relative 1e-9 of the lowest count as tied. The reviewer's example is a test. |
| 8 | Low | The `trees` extra asked for scikit-learn 1.10, which cannot be installed on Python 3.10 or 3.11, versions that `pyproject.toml` allows. | The floor is 1.3, and the reference test accepts the older `LogisticRegression` interface. That branch has never run: only 1.10.0 is installed here. |
| 9 | Medium | The lock of finding 1 was skipped when the log could not be found. Run from another folder, the relative dataset path led nowhere and the missing log read as "never scored". The same happened after the dataset file was moved. | The test part is scored only through the dataset path the run recorded, and the evaluation script refuses a run whose dataset file is not found at that path. Six tests. |
| 10 | Low | Two printed figures were still untested: the ends of the interval around the difference from the baseline, and the slope and intercept. | Both lines are asserted. |
| 11 | Low | This record was out of date after the fixes. | Brought up to date. |
| 12 | Low | Given a second name for the dataset file (a short Windows name, a link), the scoring was accepted and logged beside that name, where the evaluation script does not look. | The entry is written beside the recorded path whatever name was given. One test, which uses a symbolic link or a short name, whichever the system offers. |
| 13 | Low | If a second dataset file sits at the same relative path under the folder a command is run from, the evaluation takes that file's log for the run's. | Not changed. Stated as a limit in ADR 005. |

Findings 1 to 8 are the first reviewer's and 9 to 13 the second's. The fix of finding 12 is one line that the reviewer prescribed; it has a test and two planted bugs, and was not sent back for another review.

What the reviewers checked and found sound:

- The order of the guard on the test part (refuse, then log, then read), and the refusals of stale files.
- The calibration fit, within 4e-15 of an independent optimiser on about 400 cases.
- The cheapest cut, never beaten by a cut tried one by one in 4,000 cases, and after the change for finding 7 compared with exact arithmetic on 6,000 random cases and 60 of the size of the validation part.
- The order in which `train_trees` writes its folder, and its check of the model file's hash.
- The tests of the two exercises: they accept correct solutions and rejected the 14 wrong ones the first reviewer tried.
- After the fixes of findings 9 and 12, the flows that have to work still do: a run that was never scored on the test part, several runs with a baseline, new models after others were taken to their test result, and `evaluate --test`.

The reviewers planted bugs of their own. Of the first reviewer's 92, 77 were caught; of the 15 that survived, nine were those of findings 3 to 5, and the reviewer judged the other six harmless or of consequence only in a crash. Of the second reviewer's 22, two survived, those of finding 10, and its six in the second pass were all caught.

Not reviewed: the results tables. The first reviewer did not open `runs/`.

## Decisions made during implementation

Beyond [ADR 005](adr/005-evaluation.md):

- **The calibration fit starts from "ignore the score", not from "change nothing", and scales the logits while fitting.** The first version started Newton's method from a slope of 1 and an intercept of 0. A test with logits of plus and minus 40 broke it: every probability was 0 or 1 to many digits, the curvature was zero, the first step was of the order of 1e17, and the fit gave up and returned its starting point. The tree model's scores are that extreme, so this would have left it uncorrected without any error.
- **Each part of the split now carries its amounts.** `Part` gained an `amount` array, unscaled. The features hold the amount only as a scaled logarithm, and costs are counted in money.
- **The summary of a training run is unchanged.** Scores and evaluations are separate files in the run folder, each naming its model by hash. The rule about the order in which a run folder is written therefore stays as it was, and `train_trees` follows it.
- **The tree model file records the scaler too**, although a tree does not need one. The scoring scripts compare a model's saved scaler with the one the data file gives, to refuse a model that was trained on other rows, and that check should not have an exception.
- **`evaluate --test` reads the baseline's folder from `evaluation.json`.** A run folder that is moved between the validation and the test measurement therefore has to be evaluated on validation again first, which is allowed until its test part is scored.
- **The lock on the choices follows the model and reads the log.** The first version looked only for test scores in the run folder. See findings 1, 9 and 12 of the review.
- **The test part is scored only through the dataset path a run recorded when it was trained, and a run whose dataset file is not found is not evaluated.** Both follow from the lock reading the log: a run has to have one log, and a log that cannot be found must not read as "never scored". The price is that the scoring and evaluation commands are run from the folder the run was trained from, the repository root in every command of this record, and that a dataset file that is moved takes its runs out of use.
- **Costs within a relative 1e-9 of the lowest count as tied when the cheapest cut is chosen.** The costs are running sums of amounts, and two cuts that cost the same on paper can differ in the last digit.
- **The `trees` extra asks for scikit-learn 1.3 or newer, not 1.10.** Everything here was written and run against 1.10.0; 1.3 is the first version with the warning that the scoring script turns into a refusal of a model saved by another version.
- **One PyTorch training failed while the sixteen were being run four at a time**, with Windows refusing to replace `checkpoint.pt` ("Access is denied"). That is the edge case the milestone 3 review recorded, a file briefly held open by another program. Run again on its own it finished, and scored 0.8589, inside the range milestone 3 reported for the five seeds. No code was changed for it.

## Open items

| Item | State |
|---|---|
| Exercise 7: `roc_auc` in `src/fraudnet/metrics.py` | Done on 2026-12-29. Its 15 tests (30 with their variants) run as ordinary tests. |
| Exercise 8: `bootstrap_interval` in `src/fraudnet/evaluation/bootstrap.py` | Done on 2026-12-29. Its 17 tests (18 with their variants) run as ordinary tests. |
| The one measurement on the test part | Done on 2026-12-29, on the author's word and by the plan in ADR 005. See "The one measurement on the test part" under Results. |
| Validation intervals, and the paired comparison with the trees | Done on 2026-12-29. See "Intervals from the bootstrap" under Results; the last validation pass wrote the same figures to the `evaluation.json` files. |

To check an exercise: `python -m pytest tests/test_exercises_7_and_8.py -v`.

## Next

Nothing is left in this milestone. The test part has been opened and is not scored again, and no model, setting or cut is changed in response to its figures. Milestone 5 is packaging: continuous integration, a scoring API and a model card.
