# fraudnet

Card fraud detection with a neural network built twice: once from scratch in NumPy, to show how training works underneath a framework, and once in PyTorch, to train it properly on real data.

> **Status: work in progress.** Milestones 1 and 2 are done: the from-scratch engine is built and tested, and it trains on real card transactions. The first result is below, measured on a validation set only. The held-out test set has not been scored, and the PyTorch model and the tree baseline are still to come. The roadmap says what comes next.

## Why build it twice

A network written only with a framework shows that you can call a library. A network written only from scratch stays a toy. This repository does both and ties them together with tests:

1. **`fraudnet.engine`** is a small neural-network engine in NumPy only: automatic differentiation, layers, a numerically stable loss, and the SGD and Adam optimisers.
2. The test suite checks the engine in two independent ways. Every operation's gradient is compared with a numerical gradient (the definition of a derivative). The loss, the gradients of a whole network, and each of 25 consecutive SGD and Adam steps are compared with PyTorch at a relative tolerance of 1e-9.
3. The PyTorch model (milestone 3) then trains the same architecture on the real problem, with the tooling a real project needs.

## The problem

Card fraud is rare: in the public datasets used for this kind of work it is a small share of all transactions, from a fraction of one percent to a few percent. That makes accuracy a useless measure (a model that never flags anything is right almost every time) and puts the real work in the evaluation: precision and recall, a decision threshold chosen from the cost of a missed fraud against the cost of a blocked genuine customer, and a split by time so the model is never tested on the past.

Neural networks are not automatically the best tool for tabular data. Gradient-boosted trees often match or beat them, so this project will train that baseline too and report the comparison as it comes out.

## The data

The [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud): 284,807 transactions by European cardholders over two days in September 2013, of which 492 (0.17%) are fraud. The file is not in this repository. A script downloads it and accepts it only if its checksum matches.

The rows are split by time, not at random: the first 24 hours train the model, the next 12 hours are for validation, and the last 12 hours are a test set that stays untouched until the evaluation milestone. [ADR 003](docs/adr/003-dataset.md) gives the reasons, the alternatives and the limits of this dataset, of which the main one is that two days is a short history.

## First result on real data

The from-scratch network, trained five times with different seeds, against a single linear layer trained the same way. Figures are for the validation set: 47,445 later transactions, 96 of them fraud.

| Model | Average precision (mean of 5 seeds) | Frauds caught at probability 0.5 | False alarms at probability 0.5 |
|---|---|---|---|
| Network, hidden layers of 32 and 16 | 0.859 | 78 to 79 of 96 | 7 to 15 |
| Linear layer only | 0.856 | 50 to 61 of 96 | 0 to 2 |

Average precision is the area under the precision-recall curve; a random ranking scores about 0.002 here. The network does not rank frauds better than the linear layer: the difference is well inside the noise of a 96-fraud validation set. It catches more frauds at the default cut-off and raises more false alarms, which is a different point on the same trade-off. The details, including what was tried and what this does not show, are in the [milestone 2 progress record](docs/PROGRESS-m2-real-data.md).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The parity tests need PyTorch and are skipped without it. Install the build that matches your machine from [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU, CUDA 12.6
pip install torch --index-url https://download.pytorch.org/whl/cpu     # no GPU
```

To train on the real data:

```bash
python -m fraudnet.data.creditcard      # download the dataset (151 MB) and verify its checksum
python -m fraudnet.train_engine         # train the from-scratch network: about five seconds
python -m fraudnet.train_engine --hidden --run-dir runs/linear    # the linear control
```

Each run prints one line per epoch and writes its measurements and its model to a folder under `runs/`. The same `--seed` gives the same run.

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

## Roadmap

| Milestone | Content | State |
|---|---|---|
| 1 | From-scratch engine with gradient checks and PyTorch parity tests | Done |
| 2 | Train the from-scratch network on real transaction data | Done |
| 3 | PyTorch model: parity with the engine, then proper training | Next |
| 4 | Evaluation: tree baseline, precision-recall, cost-based threshold, calibration | Planned |
| 5 | Packaging: continuous integration, a scoring API, a model card | Planned |

Design decisions are recorded in [`docs/adr/`](docs/adr/).

## Data attribution

The dataset was collected and published by Worldline and the Machine Learning Group of the Université Libre de Bruxelles, under the Open Database License. The publishers ask for this citation: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
