# Model card: the fraudnet network

This card describes the model that [`python -m fraudnet.serve`](src/fraudnet/serve.py) answers with: what it is, what it was measured on, and what it must not be used for. It follows the headings proposed in "Model Cards for Model Reporting" (Mitchell and others, 2019). That paper was not re-read for this card, so the headings are as remembered and not checked against it.

Every figure below names the part of the data it was measured on. Every cost rests on two assumed prices, stated under "How a decision is made", and says so.

## The model in brief

| | |
|---|---|
| What it does | Gives a card transaction a score for how likely it is to be a fraud |
| Kind of model | A small neural network: 29 inputs, two hidden layers of 32 and 16 units with ReLU, one output. 1,505 weights and biases |
| Written in | NumPy alone, by the from-scratch engine of this repository ([`src/fraudnet/engine/`](src/fraudnet/engine/)). Started from the same weights and given the same batches, PyTorch trains the same network to the same weights, to within rounding ([ADR 004](docs/adr/004-pytorch-model.md)) |
| Trained on | 144,786 card transactions from the first 24 hours of a public file of two days in September 2013 |
| Measured on | The next 12 hours (validation: every choice was made here), and once on the last 12 hours (test: no choice was made here) |
| Headline result | Average precision 0.86 on the validation part and 0.80 on the test part. A single linear layer scores within 0.003 of that on both |
| Status | A learning project. Not a product, and not fit to decide about real payments |

## What it is for

It is for showing how a network is built, trained, measured and served, with every step open to inspection. It answers one narrow question: given a row in the format of the dataset's file, how does that row rank among the others for fraud, and what would two stated decision rules do with it?

## What it is not for

- **Deciding about real payments.** The reasons are under "Limits", and the first one alone is enough: the model's inputs cannot be computed for a payment that is not in the file.
- **Comparing fraud models in general.** The findings are about this file. In particular, "a network does no better than a linear layer here" is a statement about 28 inputs that were already transformed by their publishers, not about fraud detection.
- **Any use where a wrong flag harms someone and nobody checks it.** The model raises false alarms, and how many is given below.

## The data it learnt from

The file is the credit card fraud dataset published by Worldline and the Machine Learning Group of the Université Libre de Bruxelles: 284,807 transactions made by European cardholders over two days in September 2013, of which 492 are fraud. [ADR 003](docs/adr/003-dataset.md) has the details and the licence.

| Part | Hours of the file | Rows | Frauds | Fraud rate | Used for |
|---|---|---|---|---|---|
| Training | 0 to 24 | 144,786 | 281 | 0.194% | Fitting the scaler and the weights |
| Validation | 24 to 36 | 47,445 | 96 | 0.202% | Every choice: settings, the correction of the probabilities, the cut |
| Test | 36 to 48 | 92,576 | 115 | 0.124% | One measurement, on 2026-12-29, after every choice was frozen |

The split is by time, never at random, so the model is always measured on transactions made after the ones it learnt from.

**The inputs.** Each transaction has 28 numbers called V1 to V28 and an amount. The 28 numbers are what the publishers released in place of the original features, after a transformation (a principal component analysis) that they did not publish, to protect the cardholders. The model is given those 28 and log(1 + amount), each shifted and scaled by its mean and spread over the training rows. The file's time column is not an input of this model.

**The labels** are the publishers'. Nothing in the file says how a fraud was established or how long after the payment.

## How it was trained

Twenty passes over the training rows in batches of 512, with Adam at a learning rate of 0.001 and a weight decay of 0.001, on plain cross-entropy with no class weight. No early stopping: the model is the one after the last pass. Training takes about six seconds on a laptop. A seed reproduces a run exactly, and five seeds were trained.

## How it was measured

- **Ranking** by average precision, the area under the precision-recall curve. A random ranking scores about the fraud rate: 0.002 on the validation part, 0.001 on the test part. The area under the ROC curve is reported beside it and says less here, because with 0.2% fraud it is dominated by the genuine rows.
- **Honesty of the probabilities** by asking whether they add up to the number of frauds there were.
- **Decisions** by what they cost in the file's currency, under two assumed prices.
- **Intervals** by resampling the rows 1,000 times.

The method and its safeguards are in [ADR 005](docs/adr/005-evaluation.md). The full results, with the tree baseline and the linear layer, are in the [milestone 4 progress record](docs/PROGRESS-m4-evaluation.md).

## Results

### The kind of model: means over five seeds

The network and the linear layer were each trained with five seeds, and their figures are means over those. The tree model's training is not random, so there is one of it.

| Measure | Validation part | Test part |
|---|---|---|
| Average precision | 0.859 | 0.801, with a 95% interval of 0.729 to 0.864 |
| The same for a single linear layer | 0.856 | 0.800 |
| The same for gradient-boosted trees (one model) | 0.826 | 0.732 |
| Frauds its probabilities add up to, as scored | 126, where there were 96 | 161, where there were 115 |
| The same after the correction | 96.0, which the fit makes so on the rows it is fitted on | 95.7 |

### The one model of seed 0

This is the model in `runs/m4/engine-seed0` on the author's machine, served there with `python -m fraudnet.serve --run-dir runs/m4/engine-seed0`. Its file has the SHA-256 `3bc8b227…5404f3`. Training with the default settings on that machine gives the same file again.

| Measure | Validation part (47,445 rows, 96 frauds) | Test part (92,576 rows, 115 frauds) |
|---|---|---|
| Average precision | 0.852, interval 0.782 to 0.915 | 0.800, interval 0.727 to 0.864 |
| Area under the ROC curve | 0.968 | 0.967 |
| Frauds its probabilities add up to, as scored | 118.9 | 150.2 |
| The same after the correction | 96.0 | 97.6 |

Decisions of that model. **Every cost here rests on the two assumed prices below.**

| Decision | Validation part: caught, false alarms, cost | Test part: caught, false alarms, cost |
|---|---|---|
| Flag nothing | 0 of 96, 0, 12,396 | 0 of 115, 0, 18,713 |
| Flag at a probability of 0.5, as scored | 79, 15, 5,889 | 80, 1, 5,316 |
| The single cut chosen on validation | 81, 16, 5,858 | 86, 8, 4,681 |
| The expected-cost rule | 80, 21, 5,928 | 85, 10, 4,722 |

Three things to read from this.

- **The validation figures flatter the model**, as they must: everything was chosen there. Average precision is 0.05 to 0.06 lower on the test part. The lower fraud rate of the test part predicted a smaller fall than that. The rest is within what the interval allows, and is not explained.
- **About 16% of the frauds are missed on the validation part and about 26% on the test part**, by either rule: 15 or 16 of 96, and 29 or 30 of 115. Which frauds they are, and whether another model would have caught them, was not examined for this card.
- **For this one seed the single cut happened to be the cheaper rule on both parts.** Over the five seeds it was not: on the test part the expected-cost rule averaged 4,695 against 6,170 for the cut, and its cost was far steadier from seed to seed. One seed is one draw.

## How a decision is made

A score is not a decision. Two rules were measured, and the service reports both for each transaction and picks neither ([ADR 006](docs/adr/006-scoring-api.md)).

- **The single cut.** Flag when the raw score reaches a fixed value, the one that was cheapest on the validation part. For the model of seed 0 that is a probability of 0.148 as scored.
- **The expected-cost rule.** Flag when letting the payment through is expected to cost more than stopping it: probability × (amount + fee) > (1 − probability) × false-alarm cost. It uses the corrected probability and the amount, so a large payment is stopped on thinner evidence than a small one.

**The two assumed prices.** A flagged genuine payment costs 10. A missed fraud costs its amount plus a fee of 20. Both are in the file's currency, which the file does not name. Neither was measured from anything. They are placeholders for numbers a business would have to supply, and every cost in this card moves when they do.

**The correction of the probabilities.** The raw scores cannot be read as probabilities as they come: on the validation part they add up to 118.9 frauds where there were 96. Two numbers fitted on the validation part repair that (corrected score = 1.249 × score + 0.379 for seed 0). A slope above 1 stretches the scores apart, which is the repair for a model that was not sure enough, not for one that was too sure. The correction lowered the loss on the test part too. It was expected to overcount the frauds there, and it undercounted them instead: 97.6 where there were 115.

## Limits

1. **The inputs cannot be computed for a new payment.** V1 to V28 come from a transformation only the publishers have. The service can score rows from this file and rows shaped like them, and nothing else. This alone rules out real use.
2. **Two days, in 2013.** The model has seen one day of training data. It knows nothing of weekends, seasons, or how fraud has changed since. Between the two half-days it was measured on, the fraud rate fell from 0.202% to 0.124% and average precision fell with it, by more than the rate alone predicted, though not by more than the interval allows.
3. **Few frauds, so wide intervals.** The test figure of 0.80 comes with an interval of 0.73 to 0.86: with other rows of the same kind, the figure could have come out anywhere in that range. Whether two models differ is a separate question and needs its own interval, taken for the difference on the same resampled rows. Milestone 4 has one for the trees: they are behind this network by 0.07 on the test part, and that interval lies wholly above zero.
4. **It does not beat a much simpler model.** A single linear layer ranks as well on both parts. The network is kept because building it is the point of the project, not because the data needs it.
5. **The costs are assumptions.** See above. With other prices the cut moves and the comparison of the two rules can change.
6. **The cut was chosen on 96 frauds.** On the test part it was not the cheapest cut for this model. The expected-cost rule depends on the corrected probabilities being right, which was checked on one later half-day and no further.
7. **Nothing is known about who is flagged.** The file holds no attribute of a cardholder or a merchant: no country, age, card type or shop category. Whether the model's false alarms fall more heavily on some group than another could not be examined, and was not.
8. **No adversary was considered.** A fraudster who can see the scores, or probe the service, could learn what gets through. Nothing here defends against that.
9. **The service does not notice on its own that the data has moved.** The drift monitor behind `--drift` counts how the probabilities it gives out are spread, and compares that with the validation part. It warns of a change. It cannot say the model is still right, because that needs labels, and labels arrive late.

## The test part

The last 12 hours of the file were scored once, by the repository's author, on 2026-12-29, after the correction, the cut and the prices of each model had been frozen and after what was expected had been written down. The test figures in this card are from that one measurement. No model, setting or cut was changed after it, and the test part is not scored again. The service never reads the dataset at all.

## Reproducing it

```bash
python -m fraudnet.data.creditcard     # download the file and verify its checksum
python -m fraudnet.train_engine        # train: seed 0 unless --seed says otherwise
python -m fraudnet.score_engine        # score the validation part
python -m fraudnet.evaluate runs/engine
python -m fraudnet.serve               # needs: pip install -e ".[api]", on Python 3.11 or newer
```

One thing differs on the author's machine. The model of seed 0 has had its test part scored there, so its choices are frozen and `evaluate` refuses to make them again, in any folder. A run of seed 0 trained anew there cannot be evaluated a second time, and the model is served from the folder that holds its frozen evaluation, `runs/m4/engine-seed0`. On a machine where the test part has never been scored, the five commands work as written.

The same seed gives the same model on the machine it was trained on. This card makes no claim that another machine gives the same file bit for bit, so a model trained elsewhere may differ from the one of seed 0 above in its last digits.

## Licence and attribution

The dataset is published under the Open Database License. This repository holds neither the file nor a model trained on it; it holds the code that downloads the file and trains the model. The publishers ask for this citation: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
