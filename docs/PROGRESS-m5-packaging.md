# Milestone 5: packaging

Decisions are in [ADR 006](adr/006-scoring-api.md). The flow is drawn in [`diagrams/serving.md`](diagrams/serving.md). The model the service answers with is described in the [model card](../MODEL_CARD.md).

## Status

**Built on 2026-12-29. Both exercises were written on 2026-12-31; the decisions await the author's confirmation.** (The author accepted them on 2027-01-01, as written.) The from-scratch network can now be asked about one transaction over HTTP, and the answer is the one the evaluation measured: sent through the running service, the 47,445 validation transactions of a real run came back with the scores of the evaluation's own file, to within 1.8e-15, and with the decisions it had counted. The test part was not touched: the service never reads the dataset.

The work was done on the branch `users/m5-packaging` and merged into `main` through pull request 4 on 2026-12-31. All three jobs of continuous integration passed on its first run on GitHub, on 2026-12-30. That was the first run of the third job anywhere but the machine it was written on, and the first run of this milestone's code on Linux. The figures are under Evidence.

What the milestone shows, in short:

- **A model is more than its weights.** A decision needs the weights, the scaler of the training rows, the two calibration numbers, the cut and the two assumed prices. The service takes all five from one run folder and refuses a folder in which they do not belong to the same model.
- **Serving runs the code the model was trained and measured with.** There is no second version of any step, and a test compares what the service says with what the evaluation read.
- **A web framework's default is not always safe.** FastAPI's own refusal of a bad request repeats the value that was sent. When that value is NaN or infinity the refusal cannot be written as JSON, and the caller gets a 500 for what was their own mistake. The tests found this before any person did.
- **A decision can hang on the last digit of a score.** The single cut is the exact score of one validation row. Sent alone, that row, a fraud, scored one unit lower in the sixteenth digit than in a batch and was let through. The independent review found it; the tests had been written to step around it. The cut now allows for rounding.
- **The API gives both measured decisions and has no default.** Choosing one now would be choosing with the test figures in view.

## Phases

| Phase | Content | State |
|---|---|---|
| 1 | Decisions (ADR 006) | Written on 2026-12-29. Accepted by the author on 2027-01-01 |
| 2 | The scoring core: a run folder in, scores and decisions out | Done |
| 3 | The web layer and its checks on a request | Done |
| 4 | Exercises 9 and 10 left as stubs, with their tests | Done |
| 5 | The model card | Done |
| 6 | Continuous integration for the API | Done: rehearsed locally, and passed on GitHub on 2026-12-30 |
| 7 | A check against a real run, on validation rows only | Done |
| 8 | Planted bugs and an independent review | Done |

## What was built

| File | Content |
|---|---|
| `src/fraudnet/serving.py` | `Scorer`: opens an evaluated engine run and scores raw transactions. NumPy only |
| `src/fraudnet/serve.py` | The web layer: what a request must look like, four addresses, and the script. The only file that imports FastAPI |
| `src/fraudnet/explain.py` | `occlusion_contributions`, exercise 9 |
| `src/fraudnet/monitoring.py` | `ScoreMonitor`, and `population_stability_index`, exercise 10 |
| `MODEL_CARD.md` | What the model is, what it was measured on, and its limits |
| `.github/workflows/ci.yml` | A third job, with FastAPI and without PyTorch or scikit-learn |
| `pyproject.toml` | The optional extra `api` |

The four addresses:

| Address | Answer |
|---|---|
| `GET /health` | That the service is up, and the SHA-256 of the model it holds |
| `GET /model` | The model's inputs, its frozen choices, and its validation figures |
| `POST /score` | For each of 1 to 1,000 transactions: the raw score, the corrected probability, and both decisions |
| `GET /drift` | With `--drift`: how the probabilities given out are spread, beside the validation part's |

## Results

### The service against a real run

Checked on 2026-12-29 with the engine's network of seed 0 from milestone 4 (`runs/m4/engine-seed0`, model `3bc8b227…5404f3`). The service was started with `python -m fraudnet.serve --run-dir runs/m4/engine-seed0 --port 8765` and called over HTTP from a second process. **Validation rows only.** The test rows are in the file that was read, as they are for every script, and were never selected or sent.

| What was sent | What came back |
|---|---|
| All 47,445 validation transactions, 1,000 to a request, 48 requests | In 2.7 seconds. The largest difference from `scores-validation.npz` is 1.78e-15, and 75 scores differ at all |
| The same, decided by the frozen cut | 81 frauds caught and 16 false alarms: the counts in `evaluation.json` |
| The same, decided by the expected-cost rule | 80 caught and 21 false alarms: the counts in `evaluation.json`. The rule rests on the two assumed prices |
| The validation rows of the other nine engine and linear runs, through the application in one process, 1,000 to a request | The counts of each run's own `evaluation.json`, for both rules, in all nine. The largest difference in a score is 3.55e-15; for the five linear runs it is 0 |
| The one validation row whose score is the cut, alone and in batches of 2, 8, 100 and 1,000, in all ten runs | Flagged in every arrangement, after the repair described under Review. Sent alone the row scores between 4.44e-16 below its cut and 5.55e-16 above it |
| A made-up transaction: 28 zeros and an amount of 120.50 | A score of −7.28, a probability of 0.00016, flagged by neither rule |
| 27 components | 422, naming `transactions[0].components` |
| A component of NaN | 422, naming the component, without repeating the value |
| A request for contributions, with the switch off | 400 |
| `/drift`, with the switch off | 404 |
| `/docs` | 200: the page that describes the API |

The 75 scores that differ do so in the last digit or two. A matrix product can round differently when the rows are multiplied in batches of another size, and the scoring script multiplies in batches of 8,192 where these requests held 1,000.

### How long an answer takes

Measured once, on the machine the project is developed on. The first two rows were measured with nothing else running. The last two were measured while tests were running on the same machine; a run made before those started gave 14 and 54 milliseconds.

| What | Median |
|---|---|
| One transaction through `Scorer.score`, no web layer, 500 calls | 0.12 milliseconds |
| One transaction through the application in the same process (the test client, no network), 500 calls | 4.4 milliseconds |
| One transaction over HTTP on the same machine, each call opening a new connection, 200 calls | 15 milliseconds |
| 1,000 transactions in one request over HTTP | 51 milliseconds |

The network's arithmetic is a small part of an answer. Reading the request, checking it and writing the reply take the rest. No figure here says anything about many callers at once: that was not tried.

### Exercise 9 on a real run

`occlusion_contributions` was written by the repository's author on 2026-12-31. It was tried the same day on the validation part, 47,445 transactions of which 96 are fraud, through `Scorer.score(..., explain=True)`, which is the call the service makes. Every figure in this section is a validation figure. No test row was read and no run folder was written.

**On a linear layer the answer is known, and the function gives it.** For the linear run of seed 0, every contribution on every validation row equals the weight times the scaled input to within 3.1e-15, and each row's contributions add up to its score less the bias to within 4.1e-14.

**The network leans on the same few components in every seed.** For the engine's network, over the 96 frauds:

| Seed | Mean contribution, the five largest | Frauds for which V14 pushed hardest |
|---|---|---|
| 0 | V14 0.66, V12 0.43, V4 0.24, V10 0.18, V17 0.16 | 60 |
| 1 | V14 0.55, V12 0.43, V4 0.25, V10 0.17, V17 0.14 | 58 |
| 2 | V14 0.69, V12 0.46, V4 0.26, V10 0.17, V17 0.16 | 60 |
| 3 | V14 0.78, V12 0.43, V4 0.29, V10 0.17, V17 0.15 | 71 |
| 4 | V14 0.69, V12 0.45, V4 0.23, V10 0.19, V17 0.15 | 60 |

The same five lead, in the same order, in all five seeds. The linear layer of seed 0 also puts V14 first, for 52 of the 96 frauds, followed by V12, V17 and V10. The components are the publishers' mixtures of the original columns, so the names say nothing about what a payment looked like.

**Hiding one input barely moves a fraud the network is sure of.** For the network of seed 0, the 81 frauds that the single cut catches score a median of 8.64 above a row of training averages, which itself scores −7.23. Their 29 contributions add up to a median of 2.38. The largest single contribution of such a fraud has a median of 0.49; 66 of the 81 have none above 1, and 77 would still be flagged with their hardest-pushing input hidden. The evidence is spread over several inputs, and with one of them hidden the others still carry the score. So a small contribution does not show that an input mattered little. This is the limit the module's docstring names, that the contributions of a network "do not add up to anything in particular", with a size put on it. For the genuine rows the sum is closer: within 0.1 of the score's distance from the row of averages for 59% of them.

**Asking costs about 66 times the scoring.** 1,000 transactions through `Scorer.score` took 0.72 milliseconds without contributions and 47.7 with them (medians of seven calls, measured once, on the machine of the earlier figures). The function makes two calls of 29 rows for each transaction, one transaction at a time. All 47,445 rows took 2.3 seconds.

**Not checked:** hiding two or more inputs together; any other way of explaining a score, to compare with; the PyTorch and tree runs, which the service does not serve; and whether the leading components are ones a person would call suspicious, which this dataset cannot answer.

### Exercise 10 on a real run

`population_stability_index` was written by the repository's author on 2026-12-31 and tried on 2027-01-01 through `ScoreMonitor`, the class the service counts with. The rows are the validation part, 47,445 transactions of which 96 are fraud, and in one case the training part. No test row was read and no run folder was written. The model is the engine's network of seed 0 unless another is named.

**The rows the reference was made from give exactly 0.** Served again, the validation rows give an index of 0.0 in all ten runs the service can serve: five of the network and five of the linear layer.

**A sample of those same rows does not.** Rows were drawn from the validation part without replacement, 1,000 draws for each size, from seed 0:

| Rows served | Median index | 95th percentile | Draws above 0.1 | Draws above 0.25 |
|---|---|---|---|---|
| 100 | 0.022 | 0.066 | 2.3% | 2.0% |
| 1,000 | 0.004 | 0.010 | None | None |
| 10,000 | Below 0.001 | 0.001 | None | None |

So the two lines of the rule of thumb say little before about a thousand rows have been served. With 100 rows, one draw in fifty crosses 0.25 with nothing changed.

**Inside the data that may be used, the index stays low.** Hour by hour through the twelve hours of the validation part it runs from 0.002 to 0.054, and it is highest in the hours that hold the fewest rows (hour 26, with 1,752). The first six hours give 0.007 and the last six 0.002. The training part, 144,786 rows of the day before, gives 0.011 against the validation reference, although the model was fitted on those rows.

**The index watches the bulk of the payments, and the frauds are not in it.** Changes made on purpose to what is served:

| What was served | Index |
|---|---|
| The validation rows with the frauds taken out | 0.003 |
| The validation rows with every fraud served twice | 0.001 |
| The validation rows with every fraud served ten times | 0.032 |
| The validation rows with every amount multiplied by 100 | 0.0003 |
| The validation rows with V14 lower by 0.5 | 0.039 |
| The validation rows with V14 lower by 1 | 0.196 |
| The validation rows with V14 lower by 2 | 1.49 |
| Only the 97 rows that the single cut flags | 15.2 |

- **A fraud rate that doubles, or falls to nothing, is not seen.** Both stay far below 0.1, which the rule of thumb reads as "no real change". The frauds are 0.2% of the rows, and the index weighs each band by its share.
- **A shift in the input the network leans on most is seen.** V14 is that input by exercise 9. Lower by 1 on every row it lands between the two lines, and lower by 2 far past them.
- **Amounts a hundred times too large are not seen, and they change the decisions.** The score hardly moves with the amount: the largest move of a logit is 0.39, and the single cut flags 98 rows where it flagged 97. The expected-cost rule multiplies by the amount, and it flags 1,475 rows where it flagged 101.

The monitor counts the probabilities the service gives out. It does not watch the inputs, the decisions or the fraud rate, and these figures show what that leaves out.

**Not checked:** the test part. Its saved scores were not read. Whether the spread of scores moved between the validation half-day and the test half-day is a question this function could answer from those files; it would be a new figure from the test part, so it is the author's to ask. Also not checked: other bands or another floor than the defaults, the index on the inputs instead of the scores, and a service in real use, which this project does not have.

## Evidence

Run on 2026-12-29, in the project's environment (Python 3.12.1, NumPy 2.5.5, PyTorch 2.14.1, scikit-learn 1.10.0, FastAPI 0.170.4, pydantic 2.14.4, uvicorn 0.58.0, httpx2 2.18.4).

```
python -m pytest -q         867 passed, 20 xfailed in 143 seconds
ruff check                  All checks passed!
ruff format --check         100 files already formatted
```

The 20 expected failures are the tests of exercises 9 and 10. Before this milestone the suite had 755 tests. The 112 new passing ones are 39 for the scoring core, 56 for the web layer, 15 for the monitor and 2 more import rules. Eight of them were added after the review. Before the review the suite stood at 859 passed and ran in 44 seconds; why the last run took three times as long was not found. No process of this work was still running, and the machine's load during the run was not measured. The suite was run once more on 2026-12-30, before the commit and with only documents changed since: 867 passed, 20 xfailed in 54 seconds, and both `ruff` commands clean. On 2026-12-31, with exercise 9 written and the markers off its nine tests: 876 passed, 11 xfailed in 55 seconds, and both `ruff` commands clean. The 11 are the tests of exercise 10. On 2027-01-01, with exercise 10 written as well and no marker left: 887 passed and none expected to fail, in 164 seconds, and both `ruff` commands clean. That run was three times slower than the one before it; nothing in the tests had changed, and why was not looked into.

Two of the three CI jobs were rehearsed the same day in fresh virtual environments on this machine (Windows, Python 3.12.1), with the commands of the workflow file: once before the review, and again on the code as it stands after the review's fixes. These are the figures of the second rehearsal. The third job, with PyTorch and scikit-learn, is the project's environment above with FastAPI added.

```
job without-pytorch         pip install -e ".[dev]"
  ruff check                All checks passed!
  ruff format --check       100 files already formatted
  nothing optional found    exit 0 (torch, sklearn, fastapi, pydantic, uvicorn)
  python -m pytest -q       548 passed, 21 skipped, 20 xfailed in 83 seconds

job with-api                pip install -e ".[dev,api]"
  the libraries import      fastapi 0.170.4 | pydantic 2.14.4 | uvicorn 0.58.0 | httpx2 2.18.4
  torch, sklearn absent     exit 0
  python -m pytest -q       605 passed, 19 skipped, 20 xfailed in 113 seconds
```

The 57 tests that the second job runs and the first skips are the 56 of the web layer and the one that loads the whole service and looks for PyTorch and scikit-learn. Before the review the two jobs passed 544 and 597 tests. The times belong to the slow spell described above; the first rehearsal of the first job took 23 seconds. The workflow file was read with a YAML parser and holds three jobs of 7, 6 and 5 steps. **What the rehearsal does not show:** that the jobs pass on GitHub's runners, which are Linux. The first run there shows it.

**The first run on GitHub**, on 2026-12-30, for the one commit of pull request 4 (`dff2e25`, run 52786970703). The runners were Ubuntu 26.04 with Python 3.12.16, and they installed newer versions than this machine has: NumPy 2.6.0, FastAPI 0.170.6 and the CPU build of PyTorch 2.16.0, with pydantic 2.14.4, uvicorn 0.58.0, httpx2 2.18.4 and scikit-learn 1.10.0 as here.

```
job without-pytorch         success, 28 seconds
  ruff check                All checks passed!
  ruff format --check       100 files already formatted
  python -m pytest -q       542 passed, 27 skipped, 20 xfailed in 12 seconds

job with-pytorch            success, 1 minute 13 seconds
  python -m pytest -q       797 passed, 15 skipped, 20 xfailed in 22 seconds

job with-api                success, 39 seconds
  the libraries import      fastapi 0.170.6 | pydantic 2.14.4 | uvicorn 0.58.0 | httpx2 2.18.4
  python -m pytest -q       599 passed, 25 skipped, 20 xfailed in 22 seconds
```

The first and third jobs each pass six tests fewer than their rehearsal and skip six more. The runners have no dataset, and each job's log gives that as the reason for six skips. The second job has no FastAPI, so it skips the tests of the web layer as one file, and it has no graphics processor. Nothing failed, and the 20 expected failures are the two exercises in every job.

**What the passing tests establish.**

- The scores `Scorer` gives for the validation rows of a small run equal the scores file the evaluation read, to a relative 1e-9, and the same holds through HTTP and JSON. Both decisions agree row by row with the rules worked out again inside the test, and in total with the counts in `evaluation.json`.
- The prices and the calibration are the run's own and not the defaults: a run evaluated with other prices is decided with those.
- A transaction scores the same alone as among others, is decided the same by both rules, and the answers come back in the order sent. A score one unit below the cut in its last digit still counts as reaching it, and one a millionth below does not.
- A run is refused when it has no evaluation, when its evaluation names another model, when it is not an engine run, and when its list of features is not the one the code builds.
- The service works with the dataset file deleted. With the file in place, opening a run and scoring with it opens the run's own three files and nothing else: not the dataset, and not the log beside it.
- Twenty-four kinds of bad request are refused with a 422 that names the field, among them NaN and infinity written into the body as a caller could write them. The refusal holds a kind, a place and a message, and not the value. Three kinds of body that cannot be read at all are refused too, and none ends in a crash.
- The two exercise switches are off by default, and with a switch on and its exercise unwritten only that feature answers 501.
- Only `serve.py` imports the web framework, the scoring core loads without it, and the whole service loads neither PyTorch nor scikit-learn.

**What they do not establish.**

- **That the lock in `ScoreMonitor` is needed or sufficient.** No test here fails without it. A lost update needs two threads to interleave inside one addition, and no test could be made to do that reliably.
- **Anything about many requests at once**, or about a request cut off half-way.
- **That the script starts a real server.** The tests replace `uvicorn.run`. A real start was made by hand, twice, for the check above.
- **That a model trained with older feature code is refused.** The check at start-up compares the names of the features, not how they are computed. The comparison with the scores file does catch a change in the computation, for the code as it is when the test runs.
- **That rounding never moves a decision of the expected-cost rule.** The single cut has an allowance for it, described under Review. The rule has none. It would take a transaction whose expected cost of passing equals its expected cost of stopping to the sixteenth digit, and none was looked for.
- **Other versions.** The `api` extra was tried with the versions above on Windows, and with the versions of the first run on GitHub on Linux: two sets, both on Python 3.12.
- **The `/docs` page off-line.** It loads its scripts from a public address, as FastAPI sets it up.

## Planted bugs

The suite passing says little unless it would fail on broken code. One bug at a time was planted in a scratch copy of `src/` and `tests/`, and the tests of this milestone were run against the copy. A bug counts as caught when the run fails. The repository itself was never changed for this.

| What was planted | Number | Caught |
|---|---|---|
| Bugs in the code of this milestone | 93 | 93 |
| Wrong solutions of exercise 9, judged by its tests alone | 14 | 14 |
| Wrong solutions of exercise 10, judged by its tests alone | 18 | 18 |

- **All 125 are caught on the code as it now stands.** The whole list was run again after the review's fixes, with nine plants added for them: the allowance at the cut removed, put on the wrong side, made ten thousand times too wide and left unscaled, an old run crashing where it should be refused, the dataset read, the log beside it read, the refusal repeating the value, and the way out dropped from a message.
- **The first run, before the review, caught 115 of 116.** The one that passed was a wrong solution of exercise 10 that divides both sets of counts by the larger of the two totals. Every test had a reference at least as large as what it was compared with, where that mistake does no harm. Two assertions with the totals the other way round were added, and it is caught.
- **One plant was dropped as no bug at all**: handing the time on to a model that was trained without it changes nothing, because the feature code does not read the time for such a model.
- **The wrong solutions are planted on top of correct ones** that are kept outside the repository, so that the exercises stay unwritten here. Against those correct solutions all 20 exercise tests pass, and so they do against a second correct solution of exercise 9 that is written as a loop.
- Examples of what was planted in the code: no scaling, a scaler fitted on the request, the uncorrected probability, the cut applied to the corrected score, the default prices in place of the run's, an evaluation of another model accepted, the two flags swapped in the answer, unknown fields accepted, the monitor fed with raw scores, the reference taken from the uncorrected probabilities.

What this does not show: that the list is complete. It holds the mistakes that came to mind.

## Review

An independent reviewer read the whole uncommitted change in a fresh context, with the rules of `CLAUDE.md` and the decisions of ADR 006 beside it. It was asked for defects and for gaps against stated requirements, not for matters of style. Its verdict was **REQUEST_CHANGES**, with six findings. Each was checked against the code, the saved files or the real runs before anything was changed, and all six stood.

| # | Finding | What was done |
|---|---|---|
| 1 | **The single cut decided one transaction differently alone and in a batch.** The cut is the exact score of one validation row. Sent alone, that row of seed 0, a fraud, scored 2.2e-16 below its own cut and was not flagged; in a batch of 2, 8, 100 or 1,000 it was. The service therefore missed, one at a time, a fraud that `evaluation.json` counts as caught. Two tests had been written to step around exactly this row | Confirmed on the real runs: in four of the five engine runs the row was decided differently in at least one arrangement. A score within a relative 1e-9 below the cut now counts as reaching it. The two tests compare every row again, one new test gives the scorer scores one unit below, at and above the cut, and another sends the cut row alone and in batches. On all ten engine and linear runs the row is now flagged alone and in every batch size tried, and the counts for all 47,445 validation rows are still those of each run's `evaluation.json` |
| 2 | **The model card made four statements that its sources contradict or do not support.** It called the raw scores "too confident", where a slope of 1.249 says the opposite. It said the missed frauds are the ones every model ranks low, which was not looked up, and is not so for the trees on validation. It said a difference between two models smaller than one model's interval should not be read as real, against milestone 4's finding for the trees. And a table headed "means over five seeds" held the tree model, of which there is one | All four corrected. The card now gives the missed frauds as counts and shares and says that which frauds they are was not examined |
| 3 | **The card said the default commands would serve its model, and on the author's machine they cannot.** The model of seed 0 has had its test part scored, so `evaluate` refuses to write its choices again, and `serve` then told the user to run `evaluate`. A plain `python -m fraudnet.serve` there crashed with `KeyError: 'implementation'`, because `runs/engine` was written in milestone 2, before runs recorded their kind | The card names the folder the model is served from and explains why. A run without a recorded kind is refused in words. The refusal for a missing evaluation names the way out when `evaluate` would refuse |
| 4 | **The `api` extra cannot be installed on Python 3.10**, which the project allows: FastAPI 0.170, uvicorn 0.58 and httpx2 2.18 each need 3.11 | Confirmed from the installed packages' own metadata. Stated in `pyproject.toml`, the README, `CLAUDE.md` and ADR 006. The floors are kept, because no lower version was tried |
| 5 | **Two rules in `CLAUDE.md` stood under "each of these has a test" and had none.** The refusal could be made to repeat the value sent, and the service could be made to read the dataset whenever it was there, with every test still passing | A test now asserts that a refusal holds a kind, a place and a message and nothing else. Another records every file opened while a run is opened and scored, with the dataset and its log in place |
| 6 | **Some bodies get a 400, not the 422 the docs promised**: bytes that are not text, a number of 5,000 digits, brackets nested a hundred thousand deep. None is echoed and none ends in a 500 | The docs now say which refusals are the project's and which the framework's, and a test holds that neither is a crash |

**What the reviewer checked and found correct.** Serving has no second implementation of any step, and its formulas are those of `measure`. In batches of 1,000 the real run of seed 0 gives the recorded counts. Hostile input (lone surrogates, NaN, huge values, duplicate keys) produced no 500. The lock in `ScoreMonitor` is correct. Both exercises are unwritten, no solution is in the code, tests or docs, the hand-worked values are right, and three differently written correct solutions of each pass all 20 tests. Every other figure in the model card's tables and in the README section matches its source and names its part.

**What it did not check:** the third CI job on GitHub, any run on Linux or Python 3.10, the whole test suite (it ran this milestone's five files), and many requests at once.

**The fixes themselves were not reviewed a second time.** They are held by the new tests, by the planted bugs below, which were run again with plants for each fix, and by the check on the ten real runs.

One thing follows from finding 1 that is worth keeping. The two tests that stepped around the cut row were written with the code and by the same hand. The risk had been seen, judged too rare to matter, and written into the tests as an exception. On the real model it was not rare: it was certain, for one fraud. A test that carves out the awkward case is a sign that the code has an awkward case.

## Decisions made during implementation

Beyond [ADR 006](adr/006-scoring-api.md):

- **The refusal of a bad request is written by the project, not by FastAPI.** See the status above. The project's answer gives the kind of fault, the field and a message, and leaves the value out.
- **Request bodies are read strictly.** The text `"12.50"` and the value `true` are refused as amounts. FastAPI's default would have converted both. A whole number is accepted where a number is asked for.
- **Finite values can still be too large for the network's arithmetic.** A component of 1e308 passes every check at the door and can overflow inside a matrix product. The scoring core refuses any transaction whose score does not come out finite, and the web layer turns that into a 422.
- **The test client needs `httpx2`, not `httpx`.** The installed version of Starlette, which FastAPI is built on, warns that `httpx` is deprecated for its test client. The `api` extra therefore lists `httpx2`.
- **The drift monitor takes its reference from `evaluation.json`**, which already holds the validation rows per band after the correction. No scores file is opened when the service starts. It sorts what it serves into bands with the evaluation's own `reliability_table`, so the two sides cannot be banded differently, and refuses an evaluation whose bands are not the code's.
- **The scoring core refuses bad input with `ValueError`, and a run that cannot be served with `SystemExit`.** The first is a fault of one request and must not stop the service. The second happens before the service listens, and is how every script in the project refuses.
- **A request without `seconds` is accepted by a model that has no use for the time, and whatever is sent as `seconds` to such a model is not read.**

## Open items

| Item | State |
|---|---|
| Exercise 9: `occlusion_contributions` in `src/fraudnet/explain.py` | Done on 2026-12-31. Its nine tests run as ordinary tests. Behind `serve --explain` |
| Exercise 10: `population_stability_index` in `src/fraudnet/monitoring.py` | Done on 2026-12-31. Its eleven tests run as ordinary tests. Behind `serve --drift` |
| The decisions of ADR 006 | Accepted by the author on 2027-01-01, as written |
| The third CI job | Done. It passed on its first run on GitHub, on 2026-12-30, with the other two |
| Milestone 6: release | Added to the roadmap on 2026-12-30. Started on 2027-01-01: see the [milestone 6 record](PROGRESS-m6-release.md) |

To check an exercise: `python -m pytest tests/test_exercises_9_and_10.py -v`.

## Next

Milestone 6 comes next. The author added it to the roadmap on 2026-12-30: a final cleanup, a validation of the whole, and making the repository public. It has not started, and it gets a progress record of its own when it does. (It started on 2027-01-01. Its record is [here](PROGRESS-m6-release.md), and says what became of each item below.)

The list below is a first proposal for what it holds, written on the day the milestone was added. It is the author's to change.

**Cleanup**

- Exercises 9 and 10 are written, and what they show on a real run is recorded. Done on 2027-01-01: see the two sections under Results.
- The decisions of ADR 006 are confirmed or changed. Done on 2027-01-01: the author accepted them as written.
- The README, the model card, the progress records, the decision records and `CLAUDE.md` are read once more, in order, for statements that later work made untrue. The README stops saying "work in progress".
- A licence is chosen and its file added. The repository has none today, and a public repository without one gives its readers no stated right to use the code. Which licence is the author's choice.
- Whatever no longer serves a purpose goes: a flag, a helper or a paragraph that nothing uses.

**Validation**

- A fresh clone, on a machine that has never held the project: every command of the README is run as written, from the download to a served request, and what it prints is compared with what the README says it prints.
- The Python versions. `pyproject.toml` allows 3.10 and later, and this code has run on 3.12 only, here and in all three CI jobs. Each allowed version is either tried or no longer claimed.
- All three CI jobs pass on `main`.
- An independent review of the whole repository, read as a stranger would read it, and no longer one milestone at a time.
- The README says plainly what a reader can reproduce and what they cannot. The one measurement on the test part is the author's. A reader who scores it makes an opening of their own, on their own copy and in their own log.

**Going public**

- Every commit and every file that would become public is read once for what should not be: credentials, private addresses, and names of systems that are not this project's.
- The repository's settings are looked over: its description, its topics, and what protects `main`.
- The switch itself is the author's to make. No script or tool of this project makes it.
- Afterwards the public page is read as a signed-out visitor would see it: the README, the diagrams and the links.

Three things were deliberately not built and are named in ADR 006: a container image, a model committed to the repository, and serving the PyTorch network or the trees. Milestone 6 does not add them.
