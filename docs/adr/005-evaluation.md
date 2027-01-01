# ADR 005: Evaluation, a tree baseline, and the one use of the test part

## Status

Accepted, 2026-12-27.

## Context

Milestones 2 and 3 trained the network and reported two numbers for it on the validation part: average precision, and the frauds caught and false alarms raised when every transaction with a probability of at least 0.5 is flagged. That is enough to compare training runs. It is not an evaluation. Four questions are open, and the [README](../../README.md) has promised an answer to each since milestone 1:

1. **Is a neural network the right tool here?** Gradient-boosted trees are the usual first choice for tabular data. The network has so far been compared only with a single linear layer.
2. **Where should the cut be?** A probability of 0.5 is a habit, not a decision. The right cut depends on what a missed fraud costs and what a blocked genuine payment costs.
3. **Can the model's probabilities be taken at their word?** A decision based on cost multiplies a probability by an amount of money. That only makes sense if a transaction given 0.2 is a fraud about one time in five.
4. **How will the model do on transactions it has had no part in choosing?** Every setting so far was chosen on the validation part, so validation figures flatter the model by an unknown amount. [ADR 003](003-dataset.md) set the last 12 hours of the file aside to answer this once.

The fourth question is the delicate one. A test part answers it honestly only if nothing is chosen with its help, and that is easy to break without meaning to: score it, dislike the result, change a setting, score it again. This milestone therefore has to settle how the test part is opened as well as what is measured on it.

Some facts were measured before the design was fixed, with a one-off script outside the repository, on the training and validation parts only.

| Question | Measurement |
|---|---|
| Does scikit-learn's gradient-boosted tree model work on this data as it comes? | No. With its default settings and its own early stopping switched off, validation average precision was 0.446 and the validation loss 22.6, against 0.004 for the network. The model had given 51 of the 96 validation frauds a probability below 0.0001. With its default early stopping, which holds back a random tenth of the training rows, it stopped after 11 rounds and scored 0.682 with one seed and 0.525 with another. |
| Is that the library or the settings? | The settings. With the same 100 rounds and one regularisation setting changed (`l2_regularization` from 0 to 1), validation average precision was 0.826 and the loss 0.0044. |
| Is the tree model's training random? | Not with early stopping off. Two seeds gave identical scores on every validation row. |
| Do trees need the features scaled? | No. Trained on unscaled features, the model gave the same score on every validation row, to the last digit. |
| What do the frauds cost? | The 96 validation frauds add up to 10,475.63 in the file's currency, which the file does not name. Their median is 18.48, 28 of them are for 1.00 or less, and the largest is 2,125.87. |

## Decision

1. **Evaluation works on files of scores, not on models.** There are three steps. Training writes a model, as before. A scoring script, one per kind of model, turns a model and one part of the data into a file of scores. One evaluation script turns scores into measurements. The evaluation code then never needs to know whether a score came from the engine, from PyTorch or from a tree library, and all three are measured by the same lines of code.
2. **A score is a logit.** The network's raw output and the tree model's raw output are both on that scale, and the probability is one function away. Scores are stored with the labels and the transaction amounts of the same rows.
3. **Every file says which model it belongs to, by the SHA-256 of the model file.** A scores file records it, and so does an evaluation. A run folder in which the model has been trained again since it was scored is then noticed and refused, where otherwise old scores would silently be reported for a new model.
4. **The evaluation code depends on NumPy alone.** It lives in `fraudnet.evaluation` and imports neither the engine, nor the data code, nor PyTorch, nor scikit-learn. A test holds that.
5. **Ranking is measured by average precision, as before.** The precision-recall curve it summarises is now written out, with one point for each cut that catches a fraud the cut before it missed.
6. **Calibration is measured three ways, from coarse to fine**: the frauds the probabilities add up to against the frauds there were; the mean loss, which is the validation loss of the training scripts; and a table that sorts the rows into bands of probability and compares each band's mean probability with its share of frauds. The bands are fixed and unequal (cuts at 0.001, 0.01, 0.1, 0.5 and 0.9), because with 0.2% fraud almost every row has a probability near zero and equal bands would put them all in one.
7. **Probabilities are corrected by Platt scaling, fitted on the validation part.** It fits two numbers, a slope and an intercept, and passes the logit through them. Two numbers is as much as 96 frauds can support. The fitted pair is one of the choices that are frozen before the test part is scored.
8. **The cost of a decision is counted in money, under two stated assumptions.** A fraud that is not flagged costs its amount plus a fixed fee of 20. A genuine transaction that is flagged costs 10. A fraud that is flagged and a genuine transaction that is left alone cost nothing. The two numbers are assumptions for illustration and are not measured from anything; they are flags of the evaluation script, and every result that depends on them says so.
9. **Two decision rules are measured against flagging at a probability of 0.5.**
   - *The cheapest single cut.* Every possible cut is tried on the validation part and the one with the lowest total cost is kept. It needs no calibration, and it treats a payment of 1 like a payment of 2,000.
   - *The expected-cost rule.* A transaction is flagged when letting it through is expected to cost more than stopping it: probability × (amount + fee) > (1 − probability) × false-alarm cost. It uses the corrected probability as a probability, which is the reason calibration matters, and its cut moves with the amount.
10. **The tree baseline is scikit-learn's `HistGradientBoostingClassifier`**, trained on the same rows and the same features as the network. Its settings are chosen by a small search on the validation part, which is how the network's settings were chosen in milestone 2. The search and every result in it are written down in the [progress record](../PROGRESS-m4-evaluation.md). Early stopping is off, so the model is the same on every run and there is no seed to vary.
11. **scikit-learn is an optional dependency, confined to two scripts.** `train_trees` and `score_trees` import it and nothing else does; a test holds that. It is installed with `pip install -e ".[trees]"`. The tests also use it as a second opinion on the evaluation code: where scikit-learn has the same measure, the two must agree.
12. **The tree model is saved with `pickle`, and opened only if it is the file the training script wrote.** scikit-learn has no safe file format of its own. Opening a pickle file runs code found in it, so the training script records the file's SHA-256 in `metrics.json` and the scoring script refuses a file that does not match.
13. **The test part can be scored only after the choices are frozen, and every scoring of it is recorded.** A scoring script given `--part test` refuses unless the run folder holds an evaluation of the validation part for the same model. It then adds a line to a log kept beside the dataset file, and only then reads the test rows. The evaluation script, asked for the test part, takes the calibration and the cut from the validation evaluation and computes neither again. Once a model's test part has been scored, the validation evaluation of that model can no longer be written, in the folder it was scored from or in any other. The lock follows the model and not the folder: besides the test scores in the run folder it consults the log, because training repeats exactly from a seed and the same model can be made again somewhere else. That only works if a run has one log and the log can be found. The test part is therefore scored only through the dataset path the run recorded when it was trained, and the evaluation script refuses a run whose dataset file is not found at that path: a log that cannot be found must not read as "never scored".
14. **Two small pieces are left as exercises for the repository author**, as in the earlier milestones: the area under the ROC curve, and a bootstrap confidence interval. Both are switched off by default.

## The plan for the one measurement

Written on 2026-12-27, before any model was scored on the test part. The measurement is made after the two exercises are written, so that their measures are part of it.

**What is measured.** Sixteen models, each trained on the training part only, with the default settings of the repository at the commit that freezes this plan:

| Kind | Trained by | Seeds |
|---|---|---|
| Network, hidden layers of 32 and 16 | `train_engine` | 0 to 4 |
| Network, hidden layers of 32 and 16 | `train_torch` | 0 to 4 |
| Linear layer only | `train_engine --hidden` | 0 to 4 |
| Gradient-boosted trees | `train_trees` | One model: its training is not random |

**What is fixed beforehand, on the validation part, for each model:** the two calibration numbers, the cheapest single cut, and the two cost assumptions (10 and 20). They are in each run's `evaluation.json` before its test rows are read.

**What is reported, for each model, whatever it turns out to be:**

- average precision on the test part, which is the main result, and for each kind the mean and the range over its seeds;
- frauds caught and false alarms at a probability of 0.5, at the frozen cut, and under the expected-cost rule, each with its cost and with the cost of flagging nothing;
- the calibration measures before and after the frozen correction;
- each model's difference in average precision from the tree model, on the same rows;
- the area under the ROC curve, and bootstrap intervals from 1,000 resamples with seed 0, if the two exercises are written by then.

**What happens afterwards.** No model, setting or cut is changed in response to a test figure. Anything measured on the test part later is a further opening: the log counts it and the record that reports it says so.

**What is expected**, so that the result can be held against it: see the [progress record](../PROGRESS-m4-evaluation.md), where the expectations are written down with the validation results they are based on.

## Consequences

- There are more commands to run: a model has to be scored before it can be evaluated. In return the evaluation is one piece of code for three kinds of model, and the only code that reads test rows is one function.
- The guard on the test part stops accidents and does not stop intent. Deleting a file or the log gets around it. What it guarantees is that the ordinary path, the commands as documented, cannot choose anything on the test part or score it unrecorded.
- The log is found by the path of the dataset file, as the run recorded it when it was trained. A relative path, which is the default, leads to the file only from the folder the training was started in, so the scoring and evaluation commands are run from there, and from anywhere else the evaluation refuses. A dataset file that is moved leaves its runs unable to be evaluated on validation again or scored on the test part, until they are trained again or the file is put back.
- That refusal rests on the file not being found. If a second dataset file sits at the same relative path under the folder a command is run from, the evaluation takes that file's log for the run's. This was left as it is: closing it means recording an absolute path when a run is trained, a change to every training summary for a case that needs a second copy of the dataset in a second folder.
- A model trained on a copy of the dataset file under another name has the copy's log, and the counts of the two logs are not added up. Each entry records the SHA-256 of the dataset file, so that entries about the same data can be recognised.
- A model is identified by the bytes of its file. A model trained again in a way that changes those bytes and not its scores counts as another model. The tree model is such a case: its scores are the same for any number of processor threads, and its file is not.
- A cut chosen on 96 validation frauds is itself uncertain, and so are two calibration numbers fitted on them. The test measurement will show how well they carry over, and that is part of what it is for. (The measurement was made on 2026-12-29: see "The one measurement on the test part" in the [milestone 4 progress record](../PROGRESS-m4-evaluation.md).)
- The cost figures are only as good as the two assumed numbers. They show how a cut follows from costs; they are not an estimate of what fraud costs anyone.
- The validation and test parts cover different hours of the day and have different fraud rates (0.202% and 0.124%). Average precision depends on the fraud rate, so a lower figure on the test part is to be expected for that reason alone and does not by itself mean the model got worse.
- The models are not trained again on training and validation rows together before the test measurement. That would probably help, and it would also mean measuring a model that no validation figure describes.
- A tree model saved by one version of scikit-learn is not promised to open in another. The run records the version it was trained with.

Left out on purpose:

| Not included | Reason |
|---|---|
| XGBoost and LightGBM | One tree library is enough for a baseline. scikit-learn was chosen by the repository's author, and it also serves the tests as a reference for the measures. |
| Isotonic regression, and other calibration methods | They fit many more numbers than two, on 96 frauds. |
| A calibration summary in one number (expected calibration error, Brier score) | The table and the two totals say the same more plainly on data this unbalanced, where either number is dominated by the genuine rows. |
| Cross-validation | The split is by time, on purpose. Folds drawn at random would test on the past. |
| Charts written by the code | The evaluation writes the points of every curve to its JSON file. Drawing is left to whoever reads it, so that the project needs no plotting library. |
