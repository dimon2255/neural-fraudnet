# fraudnet

Card fraud detection with a neural network built twice: once from scratch in NumPy, to show how training works underneath a framework, and once in PyTorch, to train it properly on real data.

> **Status: work in progress.** Milestone 1, the from-scratch engine, is done and tested. No model has been trained on real transaction data yet, so there are no results to report. The roadmap below says what comes next.

## Why build it twice

A network written only with a framework shows that you can call a library. A network written only from scratch stays a toy. This repository does both and ties them together with tests:

1. **`fraudnet.engine`** is a small neural-network engine in NumPy only: automatic differentiation, layers, a numerically stable loss, and the SGD and Adam optimisers.
2. The test suite checks the engine in two independent ways. Every operation's gradient is compared with a numerical gradient (the definition of a derivative). The loss, the gradients of a whole network, and each of 25 consecutive SGD and Adam steps are compared with PyTorch at a relative tolerance of 1e-9.
3. The PyTorch model (milestone 3) then trains the same architecture on the real problem, with the tooling a real project needs.

## The problem

Card fraud is rare: in the public datasets used for this kind of work it is a small share of all transactions, from a fraction of one percent to a few percent. That makes accuracy a useless measure (a model that never flags anything is right almost every time) and puts the real work in the evaluation: precision and recall, a decision threshold chosen from the cost of a missed fraud against the cost of a blocked genuine customer, and a split by time so the model is never tested on the past.

Neural networks are not automatically the best tool for tabular data. Gradient-boosted trees often match or beat them, so this project will train that baseline too and report the comparison as it comes out.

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

## Roadmap

| Milestone | Content | State |
|---|---|---|
| 1 | From-scratch engine with gradient checks and PyTorch parity tests | Done |
| 2 | Train the from-scratch network on real transaction data | Next |
| 3 | PyTorch model: parity with the engine, then proper training | Planned |
| 4 | Evaluation: tree baseline, precision-recall, cost-based threshold, calibration | Planned |
| 5 | Packaging: continuous integration, a scoring API, a model card | Planned |

Design decisions are recorded in [`docs/adr/`](docs/adr/).
