# fraudnet

Card fraud detection with a neural network built twice: once from scratch in NumPy, to show how training works underneath a framework, and once in PyTorch, to train it properly on real data.

> **Status: work in progress.** Milestones 1 to 3 are done: the from-scratch engine is built and tested, it trains on real card transactions, and a PyTorch implementation of the same network follows it through a whole training run, weight for weight. The results below are measured on a validation set only. The held-out test set has not been scored, and the tree baseline is still to come. The roadmap says what comes next.

## Why build it twice

A network written only with a framework shows that you can call a library. A network written only from scratch stays a toy. This repository does both and ties them together with tests:

1. **`fraudnet.engine`** is a small neural-network engine in NumPy only: automatic differentiation, layers, a numerically stable loss, and the SGD and Adam optimisers.
2. The test suite checks the engine in two independent ways. Every operation's gradient is compared with a numerical gradient (the definition of a derivative). The loss, the gradients of a whole network, and each of 25 consecutive SGD and Adam steps are compared with PyTorch at a relative tolerance of 1e-9.
3. **`fraudnet.pytorch`** is the same architecture in PyTorch, with what a framework adds: a choice of device and precision, layers that behave differently in training and in evaluation, and checkpoints from which an interrupted run resumes exactly.
4. The two are then trained side by side on the real data, from the same starting weights and the same batches, each by its own training loop. Every epoch's measurements and the final weights have to agree.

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

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The engine, the data code and their tests need only NumPy. Everything that touches PyTorch is skipped without it. Install the build that matches your machine from [pytorch.org](https://pytorch.org/get-started/locally/), for example:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU, CUDA 12.6
pip install torch --index-url https://download.pytorch.org/whl/cpu     # no GPU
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

Each run prints one line per epoch and writes its measurements and its model to a folder under `runs/`. The same `--seed` gives the same run. The times are for the whole command on the laptop described in the [milestone 3 progress record](docs/PROGRESS-m3-pytorch-model.md), and include reading the 151 MB file and, for the last two, starting PyTorch.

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

## Roadmap

| Milestone | Content | State |
|---|---|---|
| 1 | From-scratch engine with gradient checks and PyTorch parity tests | Done |
| 2 | Train the from-scratch network on real transaction data | Done |
| 3 | PyTorch model: parity with the engine, then proper training | Done |
| 4 | Evaluation: tree baseline, precision-recall, cost-based threshold, calibration | Next |
| 5 | Packaging: continuous integration, a scoring API, a model card | Planned |

Design decisions are recorded in [`docs/adr/`](docs/adr/).

## Data attribution

The dataset was collected and published by Worldline and the Machine Learning Group of the Université Libre de Bruxelles, under the Open Database License. The publishers ask for this citation: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.
