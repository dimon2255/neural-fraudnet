# Evaluation diagrams

Milestone 4. The decisions behind these pictures are in [ADR 005](../adr/005-evaluation.md).

## From a model to measurements

Three steps, and two kinds of file between them. The evaluation never opens a model: it reads scores, and so it measures the engine's network, the PyTorch network and the tree model with the same code.

```mermaid
flowchart LR
    subgraph TRAIN["1. Train (one script per kind)"]
        TE["train_engine"]
        TT["train_torch"]
        TR["train_trees<br/>scikit-learn"]
    end
    subgraph SCORE["2. Score (one script per kind)"]
        SE["score_engine"]
        ST["score_torch"]
        SR["score_trees"]
    end
    TE -->|"model.npz"| SE
    TT -->|"model.pt"| ST
    TR -->|"model.pkl"| SR
    SE --> SV[("scores-validation.npz<br/>logits, labels, amounts,<br/>and the model's SHA-256")]
    ST --> SV
    SR --> SV
    SV --> EV["3. evaluate<br/>NumPy only"]
    EV --> EJ[("evaluation.json<br/>measurements on validation,<br/>and the choices made there")]
```

## What is chosen where

Everything that is chosen is chosen on the validation part and written down. The test part only measures.

```mermaid
flowchart TD
    VS[("scores-validation.npz")] --> FIT["Fit the two calibration numbers<br/>Try every cut, keep the cheapest"]
    FIT --> CH[("evaluation.json<br/>the frozen choices")]
    CH --> GATE{"score_* --part test<br/>Is there an evaluation.json<br/>for exactly this model?"}
    GATE -->|"no"| REFUSE(["Refused"])
    GATE -->|"yes"| LOG["Add a line to the log<br/>beside the dataset file"]
    LOG --> TS[("scores-test.npz")]
    TS --> APPLY["evaluate --test<br/>Apply the frozen choices.<br/>Fit nothing, try no cut."]
    CH --> APPLY
    APPLY --> TJ[("evaluation-test.json")]
    LOG -.->|"from now on"| LOCK["evaluation.json of this model<br/>can no longer be written,<br/>in this folder or any other"]
    TS -.->|"from now on"| LOCK
```

Four checks tie the files together. Each compares the SHA-256 of the model file, and the one for `evaluation.json` also needs the dataset file to be where the run recorded it:

| File | Refused when |
|---|---|
| `scores-validation.npz` | The model in the folder is no longer the one that was scored: it has been trained again. |
| `scores-test.npz` | It cannot be written unless `evaluation.json` exists for the same model, nor through any dataset path but the one the run was trained with. |
| `evaluation.json` | The run folder holds test scores of the model, or the log beside the dataset file lists it. Also when the dataset file is not found at the path the run recorded, since the log could then not be checked. |
| `evaluation-test.json` | The test scores, the validation evaluation and the model file do not all name the same model. |
