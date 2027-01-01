# ADR 006: A scoring API, a model card, and what packaging means here

## Status

Accepted, 2027-01-01. Proposed on 2026-12-29 and built as described below. The repository's author accepted the choices on 2027-01-01, as written.

## Context

Four milestones produced a trained network, a way to measure it, and one honest measurement on rows that no choice was made on. None of that can be used by anything but the project's own scripts. A model that is only ever scored from a file of rows prepared by the training code has not met the problem every model meets when it is put to use: the transaction arrives alone, as raw values, from a caller who knows nothing about scalers or logits.

The [README](../../README.md) has listed the fifth milestone since the start as "packaging: continuous integration, a scoring API, a model card". Continuous integration was brought forward into milestone 3. This record settles the other two, and what the tests on every push have to cover now.

Three facts shape the design.

- **A model here is more than its weights.** A decision needs five things: the weights, the scaler fitted on the training rows, the two numbers of the calibration, the cut, and the two assumed prices. The first two are in the model file. The last three are in `evaluation.json`, chosen on the validation part. A service that loaded the weights and made up the rest would be serving a different model from the one that was measured.
- **The usual way a served model goes wrong is by computing its inputs differently from training.** The amount has to become log(1 + amount) and then be shifted and scaled by the training rows' statistics, in that order, with those statistics. A second implementation of those steps inside a service is where the two drift apart, and nothing fails when they do: the scores are merely wrong.
- **This dataset cannot be served for real.** Its 28 components are the output of a transformation the publishers did not release ([ADR 003](003-dataset.md)). Nobody can compute them for a new card payment. The API can therefore score only rows shaped like the file's, and it is a demonstration of the serving path, not a service that could decide about payments.

## Decision

1. **The API serves a run folder, not a model file.** It is started with the folder of a finished, evaluated run and reads from it the model, the scaler saved with it, and the choices in `evaluation.json`: the calibration, the cut and the two assumed prices. It refuses a folder with no evaluation, and one whose evaluation names another model than the file now in the folder. That is the rule milestone 4 set for every file in a run folder, applied to one more reader.

2. **Only a run of the from-scratch engine is served.** The service then needs NumPy and a web framework and nothing else, and the network that answers is the one built in this repository. Nothing is lost in quality by that: milestone 3 showed that the engine and PyTorch train the same network. The scoring scripts already share one shape for opening a model of any kind, so a PyTorch or tree run could be added later behind the same shape. It is left out because each kind would need its own dependency in the service and its own tests.

3. **Serving runs the training code, not a copy of it.** A request is turned into the project's own `Transactions`, and from there it goes through `build_features`, the saved `Standardizer`, the function `score_engine` scores with, the `PlattScaling` of the frozen choices and `expected_cost_rule`. There is no second implementation of any step. Two tests hold that: the API's scores for the validation rows must equal the scores file that the evaluation was made from, and its decisions on those rows must add up to the counts in `evaluation.json`.

4. **The scaler is never fitted when serving, and a request is never used as a source of statistics.** Each transaction is scored on its own values and the saved numbers alone. A transaction therefore gets the same score whether it is sent alone or among a thousand others, to within the rounding of a matrix product, and a test holds that too.

   **The single cut allows for that rounding.** The cut is the exact score one validation row had when the evaluation was made, and the evaluation counted that row as flagged. Scored again in a batch of another size, the row can come out lower by one unit in the sixteenth digit. On the real runs it does: sent alone, the row of seed 0, a fraud, scored 2.2e-16 below its own cut and was let through, while in any batch it was flagged. The independent review found this. A score within a relative 1e-9 below the cut now counts as reaching it. The evaluation code is not changed: it scores each part once, in one arrangement, and its counts stay as they were.

5. **The answer gives both decisions that were measured, and chooses neither.** For each transaction the API returns the raw score, the corrected probability, and two flags: one from the cut frozen on the validation part and one from the expected-cost rule. Milestone 4 measured both rules and wrote down which did better on which part. A default chosen now would be chosen with the test figures in view, and nothing is chosen on those. A caller who wants one answer has to pick the rule, and the model card gives the figures for both, each labelled with its part.

6. **Input is checked at the door.** A transaction needs exactly 28 components and an amount that is a number and not negative. Not-a-number and infinity are refused, as is a field the API does not know, so a misspelt `amount` is an error and not a silent default. A request holds between 1 and 1,000 transactions. A model trained with the time-of-day features needs the time of each transaction and refuses a request without it. The scoring core makes the checks that matter for the arithmetic again, because it can be called without the web layer. A request that fails these checks is answered with a 422 that names the field and does not repeat the value. A body that cannot be read as JSON at all is answered by the framework with a 400 before the checks are reached.

7. **The scoring core is one module that needs NumPy alone; the web framework is an optional extra imported by one other module.** `serving.py` opens a run and scores arrays. `serve.py` is the only file that imports FastAPI, pydantic or uvicorn, and nothing imports `serve.py`. The extra is called `api` in `pyproject.toml`. FastAPI was chosen over the standard library's HTTP server because checking and documenting a request body is most of what this API does, and FastAPI does both from one declaration of the body's shape.

8. **The service keeps no record of what it scored.** It has no database and writes no file. It listens on this machine only (`127.0.0.1`) unless told otherwise, and has no login and no limit on how often it is called. Those belong to a real deployment and are not built here.

9. **The model card is one file at the top of the repository, `MODEL_CARD.md`.** It says what the model is and is not for, what it was trained and measured on, every headline figure with the part it was measured on, the two assumed prices wherever a cost appears, and the limits. It follows the headings proposed in "Model Cards for Model Reporting" (Mitchell and others, 2019), which was read for this project from memory of the paper and not checked against it line by line.

10. **Continuous integration gets a third job.** It installs the project with the `api` extra and neither PyTorch nor scikit-learn, checks that FastAPI imports and that the other two are absent, and runs the tests. The first job goes on proving that everything but the API runs with NumPy alone, where the API's tests skip themselves.

11. **Two exercises, as in every milestone, each behind a switch that is off by default.**
    - Exercise 9, `occlusion_contributions` in `explain.py`: for one transaction, how much each feature pushed the score, found by setting that feature to its training average and scoring again. Behind `serve --explain`.
    - Exercise 10, `population_stability_index` in `monitoring.py`: one number for how far the probabilities the service has handed out have moved from those of the validation part. Behind `serve --drift`.

    With a switch on and its exercise not yet written, the API answers 501 (not implemented) for that feature and goes on scoring.

## What is deliberately not built

- **A container image.** The run folder and the dataset are not in the repository, so an image would hold no model. It would only move the question of where the model comes from.
- **A model committed to the repository.** The weights are a few kilobytes, and committing them would let anyone start the API in one command. They are derived from a dataset under a share-alike licence (ADR 003), and whether trained weights count as an adapted database is a question this project has not answered. Until it is, the model is trained locally: four commands, under a minute.
- **Serving the PyTorch network or the trees.** See decision 2.
- **Reading the test part.** The API never opens the dataset. Its tests use the small files of `tests/conftest.py`, and the one check against a real run uses validation rows only.

## Consequences

- A run has to be scored and evaluated before it can be served. Training alone is not enough, and the error says which commands are missing.
- Once a model's test part has been scored, its `evaluation.json` is no longer written (ADR 005). The API only reads that file, so a frozen run is served with the choices it was measured with, which is what is wanted.
- The engine has no mode without gradients, so every request builds a small graph of tensors that is thrown away. For one transaction and a network of two small hidden layers that cost is measured in the progress record and is not a concern here. It would be for a large network.
- The comparison of feature names at start-up catches a run whose list of features differs from what the code now builds. It does not catch a change in how a feature of the same name is computed. The test that compares API scores with the scores file does, for the code as it is when the test runs.
- The drift monitor counts in memory. Restarting the service empties it, and two copies of the service would each count their own share.
- Anyone who can reach the port can use the API. It must not be put on a network as it is.
- The `api` extra needs Python 3.11 or newer, because the versions of FastAPI, uvicorn and httpx2 it was checked against do. The rest of the project still runs on Python 3.10. (That sentence had not been tried when it was written. Tried on 2027-01-01, Python 3.10 passed all tests but one, and the project's floor was then raised to 3.11: see [ADR 007](007-release.md) and the milestone 6 record.)
- On the author's machine the model of seed 0 can be served only from the folder that holds its frozen evaluation. Its test part has been scored, so `evaluate` will not write an `evaluation.json` for it again, and a run of the same seed trained anew has the same model.
