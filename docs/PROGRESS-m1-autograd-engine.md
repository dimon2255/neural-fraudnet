# Milestone 1: from-scratch engine

Progress record for the first milestone of the plan in [ADR 001](adr/001-build-the-network-twice.md). Design decisions for the engine are in [ADR 002](adr/002-engine-design.md).

## Status

Built, reviewed and tested on 2026-12-22. The two small pieces that were deliberately left unwritten as exercises, `Tensor.tanh` and the momentum branch of `SGD.step`, were written by the repository author on 2026-12-24. No open items remain.

## Phases

| Phase | State |
|---|---|
| Project scaffold: package layout, dependencies, lint configuration | Done |
| Automatic differentiation (`tensor.py`) | Done (`tanh` added on 2026-12-24) |
| Loss (`losses.py`): binary cross-entropy from logits with a positive-class weight | Done |
| Layers (`nn.py`): Linear, ReLU, Sequential, MLP | Done |
| Optimisers (`optim.py`): SGD and Adam | Done (SGD momentum added on 2026-12-24) |
| Numerical gradient checker (`gradcheck.py`) | Done |
| Tests: forward values, gradient checks, PyTorch parity, a learning test | Done |
| Independent review, and fixes for what it found | Done |

## Evidence

Command: `python -m pytest -q`, run on 2026-12-24 with Python 3.12.1, NumPy 2.5.5 and PyTorch 2.14.1 (CUDA 12.6 build).

Result: 118 passed, with no expected failures and none skipped. `ruff check` and `ruff format --check` report no findings.

The earlier run, on 2026-12-22 with the same versions, gave 115 passed and 3 expected failures. Those three were the tests for the two exercises, which now run as ordinary tests and pass.

What the passing tests establish:

- For 36 operation cases, the forward value equals the plain NumPy result and the gradient equals a numerical gradient. The cases cover broadcasting (including a new axis and a stretched axis together), a tensor used several times, an intermediate result used at different depths of the graph, and each axis and keepdims form of sum and mean.
- The loss and every parameter gradient of a three-layer network agree with PyTorch to a relative tolerance of 1e-9.
- SGD and Adam agree with PyTorch after each of 25 consecutive steps, at the same tolerance. Adam is checked with default settings, with weight decay, and with non-default betas and epsilon. Both optimisers are also checked with a parameter that has no gradient for the first three steps.
- The loss matches PyTorch at logits of plus and minus 800 without overflow, where the textbook formula returns infinity, and for targets between 0 and 1.
- A network with two hidden layers learns a circular class boundary to above 95% training accuracy, and a single linear layer trained the same way stays below 80%.
- `Tensor.tanh` returns the plain NumPy value for six inputs between -3 and 20, and its gradient equals a numerical gradient on a 3 by 4 input.
- SGD with a momentum of 0.9 agrees with a hand-written reference after 10 consecutive steps, to a relative tolerance of 1e-12. Unlike plain SGD and Adam, the momentum branch is not compared with PyTorch.

What they do not establish: anything about real transaction data, generalisation to unseen data, or speed. None of that has been measured yet. (True when this was written. Milestone 2 trained the engine on real transactions and measured it on later ones, milestone 3 compared its speed with PyTorch's, and milestone 4 measured it once on the held-back test part: see the records of [milestone 2](PROGRESS-m2-real-data.md), [milestone 3](PROGRESS-m3-pytorch-model.md) and [milestone 4](PROGRESS-m4-evaluation.md).)

## Review

An independent reviewer read the engine and tests in a fresh context and returned REQUEST_CHANGES. Each finding was confirmed with a test that failed before the fix and passes after it.

| Finding | Kind | Resolution |
|---|---|---|
| Adam shared one step counter across parameters and advanced it for a parameter with no gradient, so a parameter that joined late took a first step of the wrong size (0.0744 instead of 0.1 at a learning rate of 0.1) | Wrong result | Step count is now kept per parameter and advances only when that parameter is updated, as in PyTorch |
| The gradient of `x ** 0` was NaN at x = 0 | Wrong result | Exponent 0 returns a zero gradient |
| A layer placed twice in a `Sequential` was listed twice and updated twice per step | Wrong result (not reachable through `MLP`) | Parameters are listed once |
| Gradient checks compare backward with forward, so an operation that computed the wrong value consistently would have passed | Weak tests | Every operation case is also compared with plain NumPy |
| No test covered a missing gradient, non-default Adam settings, soft targets, the initialisation scale, the ReLU slope at zero, `out_features`, or `zero_grad` | Weak tests | Tests added for each |
| The README said the suite "proves the engine correct" and described fraud as below 1% in "the public datasets" | Overstated claims | Wording narrowed to what the tests check; the fraud-rate sentence no longer generalises from one dataset |

After the fixes, 45 separate bugs were planted in a scratch copy of the engine, one at a time, and the full suite was run against each. The first run caught 40. Two of the five survivors were changes with no effect on any result; the other three showed further gaps in the tests (a test matrix pair that happened to commute, no case combining a new and a stretched broadcast axis, and no intermediate result used at different depths). Tests were added for all five, and the second run caught 45 of 45.

Two limits on this evidence. The fixes were verified by the tests and the planted-bug run, and were not sent back for a second independent review. The planted-bug script was a one-off run outside the repository; it is not part of the test suite.

## Decisions made during implementation

- Backward functions receive the output gradient as an argument instead of reading it from the output tensor. This avoids a reference cycle between each tensor and its own backward function.
- `backward()` clears the gradients of intermediate results at the start of every pass and leaves leaf gradients to accumulate. Without the clearing, a second pass through the same graph would count intermediate gradients twice.
- Shape disagreement between logits and targets raises an error instead of broadcasting. A (N,) target against (N, 1) logits would otherwise broadcast to (N, N) and train without any visible failure.
- Adam counts steps per parameter (see Review).
- PyTorch is not a declared dependency. The right build depends on the machine, so it is installed separately and the parity tests are skipped when it is absent.

## Open items

None. The three items that were open on 2026-12-22 were closed on 2026-12-24 in commit `372d32c`.

| Item | Owner | Where | State |
|---|---|---|---|
| Exercise 1: write `Tensor.tanh` (forward and backward) | Repository author | `src/fraudnet/engine/tensor.py` | Done |
| Exercise 2: write the momentum branch of `SGD.step` | Repository author | `src/fraudnet/engine/optim.py` | Done |
| Remove the expected-failure markers once both pass | Repository author | `tests/engine/test_exercises.py` | Done |

One limit on this evidence. The exercise code was written after the independent review and the planted-bug run described under Review, so neither covers it. Its evidence is the three exercise tests listed under Evidence.

Milestone 2 does not depend on either exercise: the network uses ReLU and trains with Adam.

## Next

Milestone 2: choose and record the dataset, build the data pipeline with a split by time, and train the engine's network on real transactions.
