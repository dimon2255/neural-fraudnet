# Engine diagrams

## The graph one training step builds

A two-layer network scoring a batch `x` against labels `y`. Cylinders are the trainable parameters. Each box is one operation, one node recorded during the forward pass.

```mermaid
flowchart LR
    X["x (batch)"] --> MM1["matmul"]
    W1[("W1")] --> MM1
    MM1 --> ADD1["add"]
    B1[("b1")] --> ADD1
    ADD1 --> RELU["relu"]
    RELU --> MM2["matmul"]
    W2[("W2")] --> MM2
    MM2 --> ADD2["add"]
    B2[("b2")] --> ADD2
    ADD2 --> LOSS["bce_with_logits"]
    Y["y (labels)"] --> LOSS
    LOSS --> L(("loss"))
```

The forward pass runs left to right and produces the loss. `loss.backward()` then visits the same boxes right to left. Each box receives the gradient of the loss with respect to its output, multiplies it by its own local derivative, and passes the result to its inputs. When the walk reaches the cylinders, each holds the gradient the optimiser needs. `x` and `y` are constants, so nothing is computed for them.

## What depends on what

```mermaid
flowchart TD
    tensor["tensor.py<br/>Tensor, operations, backward"]
    losses["losses.py<br/>bce_with_logits"]
    nn["nn.py<br/>Linear, ReLU, Sequential, MLP"]
    optim["optim.py<br/>SGD, Adam"]
    gradcheck["gradcheck.py<br/>numerical gradients"]
    tests["tests/engine<br/>gradient checks, PyTorch parity, learning"]

    losses --> tensor
    nn --> tensor
    optim --> tensor
    gradcheck --> tensor
    tests --> losses
    tests --> nn
    tests --> optim
    tests --> gradcheck
```

Everything rests on `tensor.py`. The engine does not use PyTorch. Its tests do, as the reference the engine is compared with.
