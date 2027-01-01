# Serving diagrams

Milestone 5. The decisions behind these pictures are in [ADR 006](../adr/006-scoring-api.md).

## What the service reads, and when

A run is served only after it has been trained, scored and evaluated. The service reads three files once, when it starts, and never opens the dataset.

```mermaid
flowchart LR
    subgraph RUN["A run folder"]
        MJ[("metrics.json<br/>the settings and the feature names")]
        MN[("model.npz<br/>the weights and the scaler")]
        EJ[("evaluation.json<br/>the calibration, the cut,<br/>the two assumed prices")]
    end
    MJ --> OPEN["Scorer.from_run<br/>NumPy only"]
    MN --> OPEN
    EJ --> OPEN
    OPEN --> CHECK{"Is evaluation.json written<br/>for exactly this model?<br/>Are the feature names the ones<br/>the code builds now?"}
    CHECK -->|"no"| REFUSE(["Refused: the service does not start"])
    CHECK -->|"yes"| SCORER["Scorer"]
    SCORER --> APP["serve.py<br/>the only file that imports FastAPI"]
```

## One request, from raw values to an answer

Every box on the middle row is code that training or the evaluation already uses. Serving adds the two ends: checking what comes in, and shaping what goes out.

```mermaid
flowchart TD
    REQ["POST /score<br/>28 components, an amount,<br/>and the time if the model needs it"] --> DOOR{"Checked at the door:<br/>28 numbers, all finite,<br/>amount not negative,<br/>no unknown field,<br/>1 to 1,000 transactions"}
    DOOR -->|"no"| R422(["422, with the reason"])
    DOOR -->|"yes"| BF["build_features<br/>log(1 + amount)"]
    BF --> ST["Standardizer.transform<br/>the scaler saved with the model,<br/>never fitted here"]
    ST --> NET["the engine's network<br/>one logit"]
    NET --> CAL["PlattScaling<br/>slope * logit + intercept,<br/>then the probability"]
    NET --> CUT["does the logit reach<br/>the frozen cut,<br/>allowing for rounding?"]
    CAL --> RULE["expected_cost_rule<br/>p * (amount + fee) ><br/>(1 - p) * false-alarm cost?"]
    CUT --> ANS["The answer, per transaction:<br/>logit, probability,<br/>and both flags"]
    RULE --> ANS
    CAL --> ANS
```

## Who may import whom

The rule from milestone 3 for PyTorch, and from milestone 4 for scikit-learn, applied to the web framework.

```mermaid
flowchart LR
    SERVE["serve.py<br/>FastAPI, pydantic, uvicorn"] --> SERVING["serving.py"]
    SERVE --> MON["monitoring.py<br/>exercise 10"]
    SERVING --> EXP["explain.py<br/>exercise 9"]
    SERVING --> SE["score_engine.py"]
    SERVING --> SCORING["scoring.py<br/>the files of a run folder"]
    SERVING --> DATA["data/<br/>build_features, Standardizer"]
    SERVING --> EVAL["evaluation/<br/>Choices, probability,<br/>expected_cost_rule"]
    MON --> EVAL
    SE --> ENGINE["engine/"]
    SE --> SCORING
    SE --> DATA
    SCORING --> DATA
    SCORING --> EVAL
```

Nothing imports `serve.py`, and nothing but `serve.py` imports the web framework. Everything else in the picture runs with NumPy alone.
