# Data pipeline diagrams

## From the file to a trained network

Each box is one step and names the function that does it. The dashed line is the one place where statistics are measured, and it starts from the training part only.

```mermaid
flowchart TD
    HOST["Download host<br/>(two are tried in turn)"] -->|"download()<br/>accepted only if SHA-256 matches"| CSV["data/creditcard.csv<br/>284,807 rows"]
    CSV -->|"load_transactions()<br/>checks columns, numbers, labels"| TX["Transactions<br/>seconds, 28 components, amount, label"]
    TX -->|"build_features()<br/>one row at a time, no statistics"| FEAT["29 features per row<br/>28 components, log(1 + amount)"]
    TX -->|"split_by_time()<br/>cuts at hour 24 and hour 36"| SPLIT{"which part?"}
    FEAT --> SPLIT
    SPLIT -->|"hours 0 to 24"| TRAIN["Train<br/>144,786 rows, 281 frauds"]
    SPLIT -->|"hours 24 to 36"| VAL["Validation<br/>47,445 rows, 96 frauds"]
    SPLIT -->|"hours 36 to 48"| TEST["Test<br/>92,576 rows, 115 frauds"]
    TRAIN -.->|"Standardizer.fit()<br/>mean and scale"| SCALER[("scaler")]
    SCALER -->|"transform()"| TRAIN_S["Train, scaled"]
    SCALER -->|"transform()"| VAL_S["Validation, scaled"]
    SCALER -->|"transform()"| TEST_S["Test, scaled<br/>not used before milestone 4"]
    TRAIN_S -->|"fit(): mini-batches,<br/>one update per batch"| MODEL["Network<br/>fraudnet.engine MLP"]
    VAL_S -->|"evaluate() after every epoch"| SCORE["Validation loss and<br/>average precision"]
    MODEL --> SCORE
    MODEL --> FILES["runs/&lt;name&gt;/model.npz<br/>runs/&lt;name&gt;/metrics.json"]
    SCALER --> FILES
    SCORE --> FILES
```

Three things in this picture guard against measuring a model on information it should not have had:

1. The split is made on time, so every training row is earlier than every validation row, and every validation row is earlier than every test row.
2. Only the training part feeds the scaler. The validation and test parts are transformed with it and never change it.
3. Training does not use the scaled test part: the training scripts read only its row count. It exists so that milestone 4 could take one measurement that no earlier choice was tuned to. That was done on 2026-12-29, when sixteen models were each scored on it once, through `scoring.py`.

## One epoch

```mermaid
flowchart LR
    ROWS["Training rows"] -->|"shuffle<br/>(seeded)"| BATCHES["Mini-batches<br/>of 512 rows"]
    BATCHES --> STEP["For each batch:<br/>forward pass, loss,<br/>backward pass, update"]
    STEP -->|"283 updates"| DONE["End of epoch"]
    DONE --> MEASURE["Score the validation rows:<br/>loss and average precision"]
    MEASURE -->|"next epoch"| ROWS
```

One batch is one turn of the training loop from milestone 1. An epoch is that loop run once over every training row: 144,786 rows in batches of 512 is 283 updates.

## What depends on what

```mermaid
flowchart TD
    script["train_engine.py<br/>the command-line script"]
    runs["runs.py<br/>shared flags, loading the data, metrics.json"]
    training["training.py<br/>epochs, evaluate, fit"]
    metrics["metrics.py<br/>average precision, confusion counts"]
    pipeline["data/pipeline.py<br/>prepare"]
    preprocess["data/preprocess.py<br/>features, Standardizer"]
    split["data/split.py<br/>split_by_time"]
    creditcard["data/creditcard.py<br/>download, load"]
    batches["data/batches.py<br/>mini-batches"]
    engine["engine/<br/>milestone 1, unchanged"]

    script --> runs
    script --> training
    script --> pipeline
    script --> preprocess
    script --> metrics
    script --> engine
    runs --> training
    runs --> pipeline
    runs --> creditcard
    runs --> metrics
    training --> batches
    training --> metrics
    training --> engine
    pipeline --> preprocess
    pipeline --> split
    pipeline --> creditcard
    preprocess --> creditcard
```

The engine does not know about the data, and the data code does not know about the engine. In this picture only `training.py` and the script import both. Two modules that are not drawn do so as well: `score_engine.py` and `pytorch/parity.py`.
