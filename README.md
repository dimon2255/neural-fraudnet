# fraudnet

Card fraud detection with a neural network built twice: once from scratch in NumPy, to show how training works underneath a framework, and once in PyTorch, to train it properly on real data.

![A terminal runs the example. The network is trained one epoch at a time, and after each epoch a new line of a table shows what the scoring API answers about three transactions. At the tenth epoch the answer about the smallest fraud changes from pass to flag, while the largest fraud is never flagged.](docs/assets/watch-it-learn.gif)

*The output of one run of `python examples/watch_it_learn.py --seed 5`, replayed over 30 seconds; the run itself took 9. After every epoch the from-scratch network is saved, evaluated and served, and the API is asked about three transactions. Every figure is a validation figure, and the two decisions rest on two assumed prices. What the three rows show, and what they do not, is under [Fifth result](#fifth-result-watching-it-learn-through-the-api).*

> **Status: built.** The from-scratch engine is built and tested, it trains on real card transactions, a PyTorch implementation of the same network follows it through a whole training run, weight for weight, and the models have been evaluated against a tree baseline, with calibration and decisions priced in money. The from-scratch network answers over HTTP, and a [model card](MODEL_CARD.md) says what it is and is not fit for. **The held-out test set was scored once, on 2026-12-29, under a plan written down beforehand.** Its figures are in the section "On the test set"; every other result below is a validation result. This is a learning project and a demonstration: it cannot score a real payment, and the section "What you can reproduce" says what a reader can check for themselves.

## Why build it twice

A network written only with a framework shows that you can call a library. A network written only from scratch stays a toy. This repository does both and ties them together with tests:

1. **`fraudnet.engine`** is a small neural-network engine in NumPy only: automatic differentiation, layers, a numerically stable loss, and the SGD and Adam optimisers.
2. The test suite checks the engine in two independent ways. Every operation's gradient is compared with a numerical gradient (the definition of a derivative). The loss, the gradients of a whole network, and each of 25 consecutive SGD and Adam steps are compared with PyTorch at a relative tolerance of 1e-9.
3. **`fraudnet.pytorch`** is the same architecture in PyTorch, with what a framework adds: a choice of device and precision, layers that behave differently in training and in evaluation, and checkpoints from which an interrupted run resumes exactly.
4. The two are then trained side by side on the real data, from the same starting weights and the same batches, each by its own training loop. Every epoch's measurements and the final weights have to agree.

## The problem

Card fraud is rare: in the public datasets used for this kind of work it is a small share of all transactions, from a fraction of one percent to a few percent. That makes accuracy a useless measure (a model that never flags anything is right almost every time) and puts the real work in the evaluation: precision and recall, a decision threshold chosen from the cost of a missed fraud against the cost of a blocked genuine customer, and a split by time so the model is never tested on the past.

Neural networks are not automatically the best tool for tabular data. Gradient-boosted trees often match or beat them, so this project trains that baseline too and reports the comparison as it comes out.

## The data

The [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions by European cardholders over two days in September 2013, of which 492 (0.17%) are fraud. The file is not in this repository. A script downloads it and accepts it only if its checksum matches.

The rows are split by time, not at random: the first 24 hours train the model, the next 12 hours are for validation, and the last 12 hours are a test set that stayed untouched until every choice had been frozen, and was then scored once, on 2026-12-29. [ADR 003](docs/adr/003-dataset.md) gives the reasons, the alternatives and the limits of this dataset, of which the main one is that two days is a short history.

## First result on real data

The from-scratch network, trained five times with different seeds, against a single linear layer trained the same way. Figures are for the validation set: 47,445 later transactions, 96 of them fraud.

| Model | Average precision (mean of 5 seeds) | Frauds caught at probability 0.5 | False alarms at probability 0.5 |
|---|---|---|---|
| Network, hidden layers of 32 and 16 | 0.859 | 78 to 79 of 96 | 7 to 15 |
| Linear layer only | 0.856 | 50 to 61 of 96 | 0 to 2 |

Average precision is the area under the precision-recall curve; a random ranking scores about 0.002 here. The network does not rank frauds better than the linear layer: the difference is well inside the noise of a 96-fraud validation set. It catches more frauds at the default cut-off and raises more false alarms, which is a different point on the same trade-off. The details, including what was tried and what this does not show, are in the [milestone 2 progress record](docs/PROGRESS-m2-real-data.md).

## Second result: the two implementations agree

The from-scratch engine and PyTorch were each trained for 20 epochs on the 144,786 training transactions, starting from the same weights and seeing the same batches. That is 5,660 updates. Five seeds:

| Compared after 20 epochs | Largest difference over 5 seeds |
|---|---|
| Any single weight | 3.3e-16 |
| An epoch's training loss, relative | 6.7e-16 |
| An epoch's validation loss, relative | 3.7e-16 |
| An epoch's validation average precision | None: identical in all 100 epochs |

A 64-bit number carries about 16 significant digits, so these are differences of rounding. Over the same 20 epochs the weights themselves moved by about 1. The tests demand agreement to nine digits; the last-digit agreement was measured on one machine and not checked on another.

Trained by its own script from its own starting weights, the PyTorch network scores the same as the engine's, and the finding above stands in PyTorch too.

| Model | Trained by | Average precision (mean of 5 seeds) | Time for one epoch |
|---|---|---|---|
| Network, hidden layers of 32 and 16 | Engine | 0.859 | 0.15 s |
| Network, hidden layers of 32 and 16 | PyTorch, on the processor | 0.857 | 0.33 s |
| Network, hidden layers of 32 and 16 | PyTorch, on the graphics processor | 0.857 | 0.48 s |
| Linear layer only | PyTorch, on the processor | 0.856 | 0.19 s |

PyTorch is the slower of the two here, and its graphics processor slower still. A network this small leaves almost no arithmetic to speed up, and what remains is the fixed cost of each update, of which PyTorch pays more. That says something about this network's size and nothing general about PyTorch. The details are in the [milestone 3 progress record](docs/PROGRESS-m3-pytorch-model.md).

## Third result: what the models are worth

Milestone 4 adds the opponent a network has to face on tabular data, gradient-boosted trees, and asks three questions of all the models: how well they rank, whether their probabilities can be believed, and what their decisions cost. On the validation set, with five seeds for each model that has one:

| Model | Average precision | Frauds its probabilities add up to | Cost of flagging at 0.5 | Cost at the cheapest cut |
|---|---|---|---|---|
| Network, by the engine | 0.859 | 126 | 5,869 | 5,847 |
| Network, by PyTorch | 0.857 | 134 | 6,294 | 5,859 |
| Linear layer only | 0.856 | 1,587 | 8,197 | 5,848 |
| Gradient-boosted trees | 0.826 | 93.5 | 6,384 | 5,515 |

There were 96 frauds, and flagging nothing costs 12,396. The costs rest on two assumptions that are not measured from anything: a flagged genuine payment costs 10, and a missed fraud costs its amount plus 20, in the file's unnamed currency.

- **The network does not beat a single linear layer**, here as before. The trees rank a little worse, by an amount that 96 frauds may not be enough to call real.
- **Ranking well and giving honest probabilities are different things.** The linear layer ranks as well as the network and expects 16 times the frauds there were. A correction of two numbers, fitted on the validation set, brings its loss level with the network's.
- **Once the cut is chosen by cost instead of fixed at 0.5, the three kinds of model cost nearly the same**, a little under half of what fraud costs unchecked.
- **That figure is set by a few frauds the network does not see.** Half the fraud money is in 16 of the 96 frauds, the ones one network (PyTorch, seed 0) ranks below its 100 highest-scored transactions. The trees' cut reaches four of those 16, and one of the four, a fraud of 571.48, is their whole advantage in cost.

With its default settings the tree library did not work on this data: it scored 0.45 with its early stopping switched off, and 0.68 with one seed and 0.53 with another with it on. One regularisation setting fixes that. The search that found it and the full tables are in the [milestone 4 progress record](docs/PROGRESS-m4-evaluation.md).

### On the test set

Every choice above was made by looking at the validation set, so validation figures flatter the models. The last twelve hours of the file were kept out of every choice and scored once, on 2026-12-29, after the calibration, the cut and the costs of each model had been frozen. What was expected of it had been written down before.

| Model | Test average precision | 95% interval | Validation, for comparison | Cost at the cut frozen on validation | Cost by the expected-cost rule |
|---|---|---|---|---|---|
| Network, by the engine | 0.801 | 0.729 to 0.864 | 0.859 | 6,170 | 4,695 |
| Network, by PyTorch | 0.798 | 0.725 to 0.862 | 0.857 | 6,233 | 4,890 |
| Linear layer only | 0.800 | 0.727 to 0.865 | 0.856 | 6,611 | 4,775 |
| Gradient-boosted trees | 0.732 | 0.647 to 0.809 | 0.826 | 4,877 | 5,205 |

There were 115 frauds in 92,576 rows, and flagging nothing costs 18,713 under the same two assumed prices. The intervals come from resampling the test rows 1,000 times.

- **The network still does not beat a single linear layer.** Both score 0.80 on rows that no choice was made on.
- **The trees are behind**, by 0.07, and the interval of that difference lies above zero for all fifteen other models. On validation the same comparison was too close to call.
- **Every model scores lower than on validation**, and lower than the fall in the fraud rate alone predicted, though not by more than the intervals allow.
- **One expectation was wrong.** The corrected probabilities were expected to count too many frauds on the test set. For the networks and the linear layer they count too few, between 94 and 102 where there were 115, and for the trees 118.
- **A rule that weighs each payment's amount did better than one fixed cut.** It was cheaper in 13 of the 15 network and linear runs and far steadier from seed to seed.

The plan, the expectations and the full result are in the [milestone 4 progress record](docs/PROGRESS-m4-evaluation.md).

## Fourth result: the model answers a request

Milestone 5 puts the from-scratch network behind a small HTTP service. A caller sends raw values, the 28 components and the amount, and gets back the score, the corrected probability, and what each of the two decision rules would do:

```python
import json, urllib.request

body = {"transactions": [{"components": [0.0] * 28, "amount": 120.5}]}
request = urllib.request.Request(
    "http://127.0.0.1:8000/score",
    data=json.dumps(body).encode(),
    headers={"content-type": "application/json"},
)
print(urllib.request.urlopen(request).read().decode())
```

```json
{
  "model_sha256": "3bc8b227d0d3767f86807f3e374cbfc74c023fa99166cfd17642a16b3a5404f3",
  "results": [
    {
      "logit": -7.2843345982181535,
      "probability": 0.00016299523936662635,
      "flagged": {"cheapest_cut": false, "expected_cost_rule": false}
    }
  ]
}
```

That is the answer of the engine's network of seed 0 to a made-up transaction whose components are all at zero.

- **Serving runs the training code, not a copy of it.** A request goes through the same feature code, the scaler saved with the model, the same network, and the calibration and decision rules that the evaluation measured. The usual way a served model goes wrong is by computing its inputs a little differently from training, and nothing fails when that happens.
- **That is held by a test, and was checked on the real run.** Sent through the service in 48 requests, the 47,445 validation transactions came back with scores that differ from the evaluation's own file by at most 1.8e-15, and with the decisions the evaluation had counted: 81 frauds caught and 16 false alarms by the single cut, 80 and 21 by the expected-cost rule.
- **Both decisions are given, and neither is the default.** Choosing one now would be choosing with the test figures in view.
- **What the model was never meant to see is turned away at the door**: a transaction without exactly 28 components, a negative amount, not-a-number, a misspelt field, more than 1,000 transactions at once.
- **A transaction gets the same answer alone as among a thousand others.** The independent review found one that did not: the validation row whose score is the cut itself came out one unit lower in the sixteenth digit when sent alone, and was let through. The cut now allows for rounding.
- **It is a demonstration, not a service.** The 28 components come from a transformation only the dataset's publishers have, so no real payment can be scored. There is no login, and it listens on the local machine only.

The [model card](MODEL_CARD.md) gives the model's figures, each with the part it was measured on, and its limits. The decisions are in [ADR 006](docs/adr/006-scoring-api.md) and the evidence in the [milestone 5 progress record](docs/PROGRESS-m5-packaging.md).

## Fifth result: watching it learn, through the API

The from-scratch network does all its learning in one loop of eight lines, [`train_one_epoch`](src/fraudnet/training.py), shown here without its docstring and type hints:

```python
def train_one_epoch(model, optimizer, x, y, batch_size, rng, pos_weight=1.0):
    total = 0.0
    for x_batch, y_batch in iterate_minibatches(x, y, batch_size, rng):
        optimizer.zero_grad()
        loss = bce_with_logits(model(Tensor(x_batch)), y_batch, pos_weight=pos_weight)
        loss.backward()  # backpropagation: how each weight moved the loss
        optimizer.step()  # move every weight a little the other way
        total += loss.item() * len(x_batch)
    return total / len(x)
```

[`examples/watch_it_learn.py`](examples/watch_it_learn.py) calls it one epoch at a time. After every epoch it saves the network as it is, scores the validation set with it, chooses that epoch's own calibration and cut, serves the result, and sends the API three raw transactions: the smallest fraud of the validation set, its largest fraud, and its largest genuine payment.

```text
$ python examples/watch_it_learn.py --seed 5
     train: 144,786 rows, 281 frauds
validation:  47,445 rows,  96 frauds
     test:  92,576 rows, held back and not used here
seed 5, hidden layers [32, 16]
watching three validation transactions, each sent to the API alone:
  smallest fraud   amount       0.00  (a fraud)
  largest fraud    amount   2,125.87  (a fraud)
  largest genuine  amount  18,910.00  (genuine)
                          | smallest fraud        | largest fraud         | largest genuine
epoch  train loss  val AP | probability cut  rule | probability cut  rule | probability cut  rule
    1     0.13546  0.5451 |     0.00001 pass pass |     0.00118 pass pass |     0.00000 pass pass
    2     0.00846  0.6736 |     0.00000 pass pass |     0.00001 pass pass |     0.00000 pass pass
    3     0.00546  0.6980 |     0.00000 pass pass |     0.00000 pass pass |     0.00000 pass pass
    4     0.00462  0.7464 |     0.00000 pass pass |     0.00000 pass pass |     0.00000 pass pass
    5     0.00421  0.7854 |     0.00001 pass pass |     0.00001 pass pass |     0.00000 pass pass
    6     0.00392  0.8132 |     0.00268 pass pass |     0.00003 pass pass |     0.00000 pass pass
    7     0.00378  0.8284 |     0.01716 pass pass |     0.00006 pass pass |     0.00000 pass pass
    8     0.00365  0.8400 |     0.07829 pass pass |     0.00007 pass pass |     0.00000 pass pass
    9     0.00354  0.8430 |     0.09576 pass pass |     0.00006 pass pass |     0.00000 pass pass
   10     0.00353  0.8536 |     0.68407 flag flag |     0.00008 pass pass |     0.00000 pass pass
   11     0.00348  0.8597 |     0.94929 flag flag |     0.00008 pass pass |     0.00000 pass pass
   12     0.00339  0.8507 |     0.57011 flag flag |     0.00015 pass pass |     0.00000 pass pass
   13     0.00344  0.8593 |     0.98797 flag flag |     0.00026 pass pass |     0.00000 pass pass
   14     0.00344  0.8583 |     0.98072 flag flag |     0.00005 pass pass |     0.00000 pass pass
   15     0.00340  0.8606 |     0.98549 flag flag |     0.00004 pass pass |     0.00000 pass pass
   16     0.00343  0.8535 |     0.99086 flag flag |     0.00026 pass pass |     0.00000 pass pass
   17     0.00350  0.8569 |     0.96502 flag flag |     0.00005 pass pass |     0.00000 pass pass
   18     0.00347  0.8574 |     0.95339 flag flag |     0.00001 pass pass |     0.00000 pass pass
   19     0.00353  0.8590 |     0.95552 flag flag |     0.00012 pass pass |     0.00000 pass pass
   20     0.00354  0.8615 |     0.94913 flag flag |     0.00008 pass pass |     0.00000 pass pass
20 epochs in 9.0 seconds; each one is a run that can be served, under runs\watch
cut: the single cut chosen on validation. rule: the expected-cost rule, which rests
on two assumed prices (10 for a false alarm, the amount plus 20 for a missed fraud).
```

The script ends by printing the API's whole answer about the smallest fraud, after the first epoch and after the last:

```json
{
  "model_sha256": "71b3e70e97f7f10a78e2a09787b3d4e8b890c8b00d201b57f2bb1e72bc93d561",
  "results": [
    {
      "logit": -52.1183263850433,
      "probability": 1.4573409636342224e-05,
      "flagged": {"cheapest_cut": false, "expected_cost_rule": false}
    }
  ]
}
```

```json
{
  "model_sha256": "26ea728ad677edf5f2eafe0ab8b559ccb9db8052a3ec7ad31d9a5bac89954000",
  "results": [
    {
      "logit": 1.9271319154085123,
      "probability": 0.9491313335273219,
      "flagged": {"cheapest_cut": true, "expected_cost_rule": true}
    }
  ]
}
```

Every figure here is a validation figure, and the two decisions rest on the two assumed prices.

- **A fraud is learnt while you watch.** The smallest fraud, a payment of 0.00, gets a probability of 0.00001 after one epoch and 0.95 after twenty. Both decision rules flag it from the tenth epoch on.
- **The largest fraud is never seen.** It never gets a probability above 0.002. That is the finding of milestone 4 in one row: the money is in frauds the model does not find.
- **The largest genuine payment is never flagged**, by either rule. The expected-cost rule weighs the amount, and under the two assumed prices it would stop a payment of 18,910.00 at a probability above 0.0005. The network never gave it more than 0.000001.
- **Every line is a complete model.** The script leaves twenty run folders, each with that epoch's network, its own calibration and its own cut. `python -m fraudnet.serve --run-dir runs/watch/epoch-01` serves the network as it was after one epoch.
- **The loop in the example is the loop of `train_engine`, to the byte.** With the default seed, 0, the twentieth epoch wrote a model file with the same SHA-256 as the seed 0 run of milestone 4, and the project stopped the example there: that model's test set was scored on 2026-12-29, so its choices may not be made a second time, in any folder. That is why the output above is from seed 5, which was run once and is shown as it came out. A copy of the repository that has never scored its test set runs to the end with the default seed.
- **The three rows are picked by amount, and the pick was changed once.** The first choice had the first fraud in the file's order in place of the smallest. With seed 0 it showed three rows on which nothing ever happens, because that fraud is also one the network never finds.
- **The smallest fraud is one of seven, and not a typical one.** Seven frauds of the validation set have an amount of 0.00, and the one watched is the first of them in the file. Five of the other six are flagged by the single cut after the first epoch already, and by the expected-cost rule after the second or third. The row shows that a fraud can be learnt late. It does not show how quickly a fraud of this kind is usually found.

The API is asked inside the script's own process, through FastAPI's test client: the checks, the handlers and the JSON of the service, with no port opened. The tests compare each epoch's folder with what `train_engine --epochs N` writes, weight for weight. The details are in the [milestone 6 progress record](docs/PROGRESS-m6-release.md).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Python 3.11 or newer is needed.

The engine, the data code, the evaluation, the scoring core of the service and their tests need only NumPy. Everything that touches PyTorch, scikit-learn or FastAPI is skipped without it. Install the PyTorch build that matches your machine from [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU, CUDA 12.6
pip install torch --index-url https://download.pytorch.org/whl/cpu     # no GPU
pip install -e ".[trees]"                                              # scikit-learn, for the tree baseline
pip install -e ".[api]"                                                # FastAPI and uvicorn, for the scoring service
```

To train on the real data:

```bash
python -m fraudnet.data.creditcard      # download the dataset (151 MB) and verify its checksum
python -m fraudnet.train_engine         # train the from-scratch network: about 6 seconds
python -m fraudnet.train_engine --hidden --run-dir runs/linear    # the linear control
python -m fraudnet.train_torch          # train the PyTorch network: about 12 seconds
python -m fraudnet.train_torch --resume # continue a run that was interrupted
python -m fraudnet.pytorch.parity       # train both side by side and print how far apart they end: about 15 seconds
```

Each training run prints one line per epoch and writes its measurements and its model to a folder under `runs/`. The same `--seed` gives the same run. The times are for the whole command on the laptop described in the [milestone 3 progress record](docs/PROGRESS-m3-pytorch-model.md), and include reading the 151 MB file and, for the last two, starting PyTorch.

To evaluate what was trained:

```bash
python -m fraudnet.train_trees          # train the tree baseline: about 3 seconds
python -m fraudnet.score_engine         # score the validation set with each model: 1 to 3 seconds each
python -m fraudnet.score_torch
python -m fraudnet.score_trees
python -m fraudnet.evaluate runs/engine runs/torch runs/trees --baseline runs/trees
```

A scoring script writes a model's score for every validation transaction to its run folder. `evaluate` reads those files, prints a report for each run, and writes the measurements to `evaluation.json` together with the two choices it made on the validation set: the calibration and the cheapest cut. Scoring the test set (`--part test`) is refused until those choices exist, and every scoring of it is recorded in a log beside the dataset file. Once a model's test set has been scored, the choices made for that model can no longer be made again. The commands are meant to be run from the repository root: the log is found through the dataset path given at training.

To serve what was trained and evaluated:

```bash
python -m fraudnet.serve                # serves runs/engine on http://127.0.0.1:8000
```

The service needs a run of `train_engine` that has been scored and evaluated, because it answers with the calibration and the cut that `evaluate` chose. Open http://127.0.0.1:8000/docs in a browser for a description of every address and a form to try them. `--explain` and `--drift` switch on the two features that were left as exercises 9 and 10. Both are written.

To watch the network learn, with the API asked after every epoch:

```bash
python examples/watch_it_learn.py       # 20 epochs, each saved, scored, evaluated and served: about 10 seconds
```

It needs the dataset and the `api` extra, and is described under "Fifth result" above.

## What you can reproduce

- **What was measured on the training and validation sets.** The tables give means over seeds 0 to 4, and a seed reproduces a run exactly: the commands above train, score and evaluate one seed, and `--seed` and `--run-dir` give the others. Two checks have no command of their own, the 47,445 transactions sent through the service and the count of the 16 frauds; the progress records of milestones 5 and 4 say how each was made. The figures in this README came from one laptop. In a fresh clone on that laptop, with newer versions of NumPy and PyTorch, the engine's model of seed 0 came out the same file, byte for byte, and the service gave the answer printed above to the last digit. Another processor was not tried, and the last digits of a floating-point result can differ there.
- **The agreement between the two implementations.** `python -m fraudnet.pytorch.parity` trains both side by side and prints how far apart they end.
- **The tests**, with no dataset and no graphics processor: `pytest` builds small files in the dataset's format.
- **Not the test-set figures as they stand here.** The one measurement on the test set was made once, on the author's copy, and its log is a file beside the author's dataset, copied into the [milestone 4 progress record](docs/PROGRESS-m4-evaluation.md). The code lets you score the test set of your own copy (`--part test`, after the validation set has been evaluated), and it will write a log of your own. That is an opening of your own: it can be compared with the figures here, and it does not repeat them as a fresh measurement would, because the figures are now known.

The project asks for Python 3.11 or newer. Continuous integration runs the tests that need NumPy alone, and those of the API, on 3.11, 3.12, 3.13 and 3.14, on every pull request and every push to `main`. The tests that need PyTorch or scikit-learn run on 3.12 only. The [milestone 6 progress record](docs/PROGRESS-m6-release.md) says what was tried where.

## The engine in a few lines

```python
import numpy as np
from fraudnet.engine import MLP, Adam, Tensor, bce_with_logits

# Points inside a circle are class 1: no straight line separates the classes.
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, size=(400, 2))
y = ((x**2).sum(axis=1, keepdims=True) < 0.4).astype(float)

model = MLP(in_features=2, hidden_sizes=[16, 16], rng=rng)
optimizer = Adam(model.parameters(), lr=0.02)

for step in range(300):
    optimizer.zero_grad()
    loss = bce_with_logits(model(Tensor(x)), y)  # forward pass builds the graph
    loss.backward()  # backpropagation
    optimizer.step()  # update the weights
```

Where to read:

| File | What it teaches |
|---|---|
| [`src/fraudnet/engine/tensor.py`](src/fraudnet/engine/tensor.py) | Backpropagation: the chain rule applied once per operation, in reverse order |
| [`src/fraudnet/engine/losses.py`](src/fraudnet/engine/losses.py) | Why the loss is computed from logits, and how class imbalance enters it |
| [`src/fraudnet/engine/nn.py`](src/fraudnet/engine/nn.py) | Layers and weight initialisation |
| [`src/fraudnet/engine/optim.py`](src/fraudnet/engine/optim.py) | SGD and Adam |
| [`src/fraudnet/engine/gradcheck.py`](src/fraudnet/engine/gradcheck.py) | Numerical gradient checking |
| [`src/fraudnet/data/split.py`](src/fraudnet/data/split.py) | Why the data is split by time and not at random |
| [`src/fraudnet/data/preprocess.py`](src/fraudnet/data/preprocess.py) | Features, and scaling without leaking the future into training |
| [`src/fraudnet/training.py`](src/fraudnet/training.py) | Mini-batches, epochs and measuring on held-out rows |
| [`src/fraudnet/metrics.py`](src/fraudnet/metrics.py) | Average precision, and why accuracy is not used |
| [`src/fraudnet/pytorch/model.py`](src/fraudnet/pytorch/model.py) | The same network in PyTorch, and moving weights between the two implementations |
| [`src/fraudnet/pytorch/training.py`](src/fraudnet/pytorch/training.py) | The training loop again, with training and evaluation modes |
| [`src/fraudnet/pytorch/parity.py`](src/fraudnet/pytorch/parity.py) | How two implementations are shown to compute the same thing |
| [`src/fraudnet/pytorch/saving.py`](src/fraudnet/pytorch/saving.py) | What a checkpoint must hold for a run to resume exactly |
| [`src/fraudnet/evaluation/curves.py`](src/fraudnet/evaluation/curves.py) | The precision-recall curve: every cut a ranking allows |
| [`src/fraudnet/evaluation/calibration.py`](src/fraudnet/evaluation/calibration.py) | Whether a probability can be taken at its word, and a two-number repair |
| [`src/fraudnet/evaluation/cost.py`](src/fraudnet/evaluation/cost.py) | Pricing a decision, and two ways of choosing where to cut |
| [`src/fraudnet/train_trees.py`](src/fraudnet/train_trees.py) | Gradient-boosted trees, and why the defaults fail on rare fraud |
| [`src/fraudnet/scoring.py`](src/fraudnet/scoring.py) | How a test set is kept honest: choices first, then one recorded use |
| [`src/fraudnet/serving.py`](src/fraudnet/serving.py) | Scoring one raw transaction with the code the model was trained and measured with |
| [`src/fraudnet/serve.py`](src/fraudnet/serve.py) | A web layer that only checks what comes in and shapes what goes out |
| [`src/fraudnet/explain.py`](src/fraudnet/explain.py) | Asking a network which inputs moved a score (exercise 9) |
| [`src/fraudnet/monitoring.py`](src/fraudnet/monitoring.py) | Noticing that the data has moved since the model was measured (exercise 10) |
| [`examples/watch_it_learn.py`](examples/watch_it_learn.py) | The whole chain on one screen: train an epoch, save, score, evaluate, serve, ask |

## Roadmap

| Milestone | Content | State |
|---|---|---|
| 1 | From-scratch engine with gradient checks and PyTorch parity tests | Done |
| 2 | Train the from-scratch network on real transaction data | Done |
| 3 | PyTorch model: parity with the engine, then proper training | Done |
| 4 | Evaluation: tree baseline, precision-recall, cost-based threshold, calibration | Done; the test set was scored once, on 2026-12-29 |
| 5 | Packaging: continuous integration, a scoring API, a model card | Built on 2026-12-29; both exercises were written on 2026-12-31 |
| 6 | Release: a licence, a final cleanup, a validation of the whole from a fresh clone, and making the repository public | Prepared on 2027-01-01. Making it public is a step only its author takes |

Each milestone has a progress record under [`docs/`](docs/), with its results, the commands that were run, what the tests establish and what they do not, and what an independent review found. Design decisions are recorded in [`docs/adr/`](docs/adr/).

## Licence

The code and the documents of this repository are under the [MIT licence](LICENSE): use them, copy them and change them, and keep the copyright notice.

The dataset is not part of this repository and is not covered by that licence. It has its own terms, given below.

## Data attribution

The dataset was collected and published by Worldline and the Machine Learning Group of the Université Libre de Bruxelles, under the Open Database License. The publishers ask for this citation: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
