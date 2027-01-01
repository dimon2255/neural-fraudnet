# PyTorch training diagrams

Milestone 3. The decisions behind these pictures are in [ADR 004](../adr/004-pytorch-model.md).

## The parity check

Two networks, two training loops, one comparison. The starting weights, the batches, the 64-bit arithmetic and the optimiser settings are the same on both sides, so that any difference in the comparison can only come from the implementations.

```mermaid
flowchart TD
    SEED["One seed"] --> RNG["NumPy generator"]
    RNG -->|"draws the starting weights"| EW["Engine network<br/>fraudnet.engine.MLP"]
    EW -->|"copy_engine_weights()<br/>every weight transposed"| TW["PyTorch network<br/>TorchMLP, 64-bit"]
    RNG -->|"the generator itself"| ES["The engine's shuffle"]
    RNG -->|"a copy of its state"| TS["The same shuffle again<br/>EngineOrderBatches"]

    EW --> EF["fraudnet.training.fit()<br/>the engine's Adam"]
    ES --> EF
    TW --> TF["fraudnet.pytorch.training.fit()<br/>torch.optim.Adam"]
    TS --> TF

    EF --> CMP{"compare"}
    TF --> CMP
    CMP --> OUT["After every epoch: training loss,<br/>validation loss, average precision<br/>After the last epoch: every weight"]
```

Three things are made equal before training starts:

1. **The starting weights.** The engine draws them and they are copied into the PyTorch network. The engine stores a layer's weight as (inputs, outputs) and PyTorch as (outputs, inputs), so each one is transposed.
2. **The batches.** The engine shuffles with a NumPy generator. A copy of that generator, taken after the weights were drawn, repeats the same shuffles for PyTorch.
3. **The arithmetic.** PyTorch runs in 64-bit on the processor, as the engine does, with the same optimiser settings.

What is deliberately not shared is the code that trains. Each network is trained by its own loop, the one its training script uses.

## One epoch in the PyTorch loop

```mermaid
flowchart TD
    START(["Next epoch"]) --> STOP{"Early stopping on,<br/>and should_stop() says stop?"}
    STOP -->|"yes"| RESTORE["Put the best weights back"]
    RESTORE --> DONE(["Training ends"])
    STOP -->|"no"| TRAIN["model.train()<br/>For every batch: forward pass, loss,<br/>backward pass, optimiser step,<br/>schedule step"]
    TRAIN --> EVAL["model.eval() and torch.no_grad()<br/>Score the validation rows"]
    EVAL --> BEST{"Early stopping on,<br/>and the best score so far?"}
    BEST -->|"yes"| COPY["Copy the weights"]
    BEST -->|"no"| CKPT
    COPY --> CKPT["Write checkpoint.pt"]
    CKPT --> LAST{"Was that the last epoch?"}
    LAST -->|"no"| START
    LAST -->|"yes"| RESTORE2["Put the best weights back,<br/>if any were copied"]
    RESTORE2 --> DONE
```

Compared with the engine's loop in [data-pipeline.md](data-pipeline.md), three things are new.

- **Two modes.** `model.train()` and `model.eval()` tell layers such as dropout which of the two they are doing. Each function sets the mode it needs, so the order in which they are called cannot leave the model in the wrong one.
- **No gradient bookkeeping while scoring.** Inside `torch.no_grad()` PyTorch does not record operations for a backward pass. The engine cannot switch that off.
- **A checkpoint at the end of every epoch.**

## What a checkpoint holds

A run that is resumed has to come out exactly as if it had never stopped. Each row is something that carries over from one epoch to the next, and what would go wrong without it.

| In the checkpoint | Without it, a resumed run would |
|---|---|
| The weights | Start again from random weights |
| The optimiser's running averages (Adam keeps two per weight) | Take different steps, because the averages would restart from zero |
| The position of the learning-rate schedule | Use the learning rate of the first update again |
| The state of the shuffle generator | Put the rows in a different order |
| The state of PyTorch's global generator | Drop different values in the dropout layers |
| The measurements of every finished epoch | Number its epochs from 1 again, and lose the scores the stopping rule needs |
| The best weights so far | End with other weights when the best epoch came before the interruption |
| The run's settings | Be continued under settings it was not started with; a mismatch is refused |
| A fingerprint of the training and validation rows | Be continued on other data without anyone noticing, since the settings hold the file's path and not its content; a mismatch is refused |

## What depends on what

Solid arrows are imports inside the repository. The picture shows training only. Everything in the shaded box imports PyTorch, and nothing else in the picture does. One module that is not drawn imports it too: `score_torch.py`, which milestone 4 added to score a trained model.

```mermaid
flowchart TD
    te["train_engine.py<br/>script: the engine's network"]
    tt["train_torch.py<br/>script: the PyTorch network"]
    runs["runs.py<br/>shared flags, summary, metrics.json"]
    training["training.py<br/>the engine's loop, should_stop"]
    metrics["metrics.py"]
    data["data/<br/>milestone 2"]
    engine["engine/<br/>milestone 1"]

    subgraph pytorch ["Imports PyTorch"]
        tt
        pm["pytorch/model.py<br/>TorchMLP, copy_engine_weights, Dropout"]
        pt["pytorch/training.py<br/>the PyTorch loop"]
        ps["pytorch/saving.py<br/>model.pt, checkpoint.pt"]
        psch["pytorch/schedule.py<br/>learning-rate schedules"]
        par["pytorch/parity.py<br/>both loops, side by side"]
    end

    te --> runs
    te --> training
    te --> engine
    te --> data
    te --> metrics
    tt --> runs
    tt --> pm
    tt --> pt
    tt --> ps
    tt --> psch
    tt --> data
    tt --> metrics
    par --> runs
    par --> training
    par --> pt
    par --> pm
    par --> engine
    par --> data
    ps --> pm
    ps --> pt
    ps --> training
    ps --> data
    pm --> engine
    pt --> training
    pt --> metrics
    runs --> data
    runs --> training
    runs --> metrics
    training --> engine
    training --> data
    training --> metrics
```

Two rules can be read off this picture, and a test holds each of them:

1. **No arrow leaves the engine or the data code towards the other.** The engine knows nothing about the data, and the data code knows nothing about the engine.
2. **No arrow leads from outside the shaded box into it.** The engine, the data code and `train_engine.py` therefore run without PyTorch installed.

The PyTorch loop takes two things from `training.py`: the record of one epoch (`EpochResult`) and the stopping rule (`should_stop`). They are the same for both implementations, so they exist once.
