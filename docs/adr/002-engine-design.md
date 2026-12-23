# ADR 002: Design of the from-scratch engine

## Status

Accepted, 2026-12-22.

## Context

The engine has to be correct, small enough to read, and fast enough to train a multi-layer perceptron on a few hundred thousand rows on a laptop. Those three aims decide most of its design.

## Decision

1. **Automatic differentiation works on whole arrays, not single numbers.** Each operation (matrix multiply, add, ReLU) is one node in the graph and one NumPy call. A design that tracks every scalar separately is easier to write but would need millions of Python objects per training step.
2. **Reverse mode.** The loss is one number and the parameters are many, so one backward pass yields every gradient.
3. **Each operation records a backward function when it runs.** `Tensor.backward()` sorts the recorded graph so that every node comes after the nodes it was computed from, then calls the backward functions in reverse. The sort uses an explicit stack, so graph depth is not limited by Python's recursion limit.
4. **Four arithmetic operations carry gradient code: add, multiply, power and matrix multiply.** Negation, subtraction and division are written in terms of those, which leaves fewer places for a gradient to be wrong.
5. **Broadcasting is undone by summation.** When NumPy stretches a value across an axis in the forward pass, the backward pass sums the gradient over that axis.
6. **Binary cross-entropy takes logits and is a single operation.** Computing a sigmoid and then a logarithm returns infinity for confident predictions. The combined form is stable and has a short closed-form gradient. It takes a positive-class weight, because fraud is rare.
7. **Everything is 64-bit floating point.** It makes numerical gradient checks tight and lets the parity tests demand agreement with PyTorch to nine or more significant digits. Speed is not the engine's purpose.
8. **Randomness is passed in.** Layers take a `numpy.random.Generator`; nothing reads global random state, so every run is reproducible from one seed.

## Consequences

- Only the operations a tabular network needs exist. Convolutions, indexing and reshaping are out of scope.
- Matrix multiplication accepts 2-D arrays only.
- A tensor's data must not be changed between the forward pass and the backward pass, because backward functions read the values the forward pass used. The engine does not detect a violation; the standard order of a training step (forward, backward, optimiser step) never causes one.
- The linear layer stores its weight as (inputs, outputs), the transpose of PyTorch's layout. Code that copies weights between the two implementations has to transpose.
- The engine keeps the gradient of every intermediate result until the next backward pass, which costs memory in exchange for simplicity.
