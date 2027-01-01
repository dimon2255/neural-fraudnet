# ADR 001: Build the network twice, on card fraud detection

## Status

Accepted, 2026-12-22.

## Context

The repository has two goals that pull in different directions. It should show an understanding of how neural networks are trained, which a project built only on a framework does not show, because the framework does the differentiation. It should also solve a realistic problem with sound training and evaluation practice, which a from-scratch implementation alone does not show, because it stays small and slow.

The problem itself had to be one where the modelling decisions matter more than the size of the model, and where a network small enough to train from scratch on a laptop is a reasonable choice.

## Decision

1. Build the network twice in one repository.
   - `fraudnet.engine` is written in NumPy only: automatic differentiation, layers, a loss and optimisers.
   - A PyTorch implementation of the same architecture is trained on the real data with full tooling.
2. Connect the two with tests. The engine is checked against numerical gradients and against PyTorch, so the claim that it is correct rests on evidence and not on inspection.
3. Use card fraud detection on public tabular data as the problem. The dataset is chosen at the start of milestone 2 and recorded in its own ADR.
4. Train a gradient-boosted tree baseline and report the comparison as it comes out, including if the trees win.
5. Use public data only.

## Consequences

- The engine only needs the operations a tabular network uses, so it stays small enough to read in one sitting.
- Fraud is rare, so accuracy cannot be the headline measure. The evaluation has to cover precision and recall, a threshold chosen from costs, and a split by time. That work is planned for milestone 4. (It is done. The split by time came with milestone 2, and milestone 4 did the rest: see the [milestone 4 progress record](../PROGRESS-m4-evaluation.md).)
- The neural network may lose to the tree baseline on this kind of data. That result would be reported, not hidden; the purpose of the project is to show the method, not to claim a record.
- Two implementations mean two code paths to keep in agreement. The parity tests carry that cost.
