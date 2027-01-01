# ADR 003: The ULB credit card dataset, split by time

## Status

Accepted, 2026-12-24.

## Context

[ADR 001](001-build-the-network-twice.md) left the choice of dataset to the start of milestone 2. The dataset has to be public card fraud data, usable in a public repository, and small enough for the NumPy engine, which [ADR 002](002-engine-design.md) sized for a few hundred thousand rows on a laptop. It also needs a time column, because the plan calls for a split by time.

Four candidates were checked against their own pages and licence texts on 2026-12-24.

| Candidate | Rows | Fraud rate | Time covered | Real data | Access and licence |
|---|---|---|---|---|---|
| ULB credit card fraud (`creditcard.csv`) | 284,807 | 0.17% | 2 days | Yes | No login; Open Database License |
| IEEE-CIS (Vesta) | 590,540 | 3.5% | About 6 months | Yes | Login and competition rules; non-commercial use; no redistribution |
| Fraud Detection Handbook | 1,754,155 | 0.84% | 183 days | No, simulated | No login; the data files carry no licence |
| Sparkov (`kartik2112/fraud-detection`) | 1,852,394 | 0.52% | 2 years | No, simulated | No login; CC0 |

No other real, labelled card fraud dataset with a usable time column was found that is still openly hosted.

## Decision

1. **Use the ULB credit card fraud dataset.** It is the only candidate that is real, needs no login, and has a licence that allows this use. Every column is numeric and no value is missing, so the from-scratch engine can train on it without an encoding step it does not have.
2. **Do not commit the data.** A script downloads the file and accepts it only if its SHA-256 is `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. Two hosts are tried in turn; the checksum, not the host, decides whether a download is accepted.
3. **Split by time at fixed points, not at random.** Training uses the first 24 hours, validation the next 12 and test the last 12. The cut is made on the time value, so transactions in the same second are never separated.
4. **Fit and score no model on the test part until milestone 4.** Milestones 2 and 3 choose settings on the validation part only. The test part then gives one measurement that no model setting was tuned to. One use of the test part was made, and it is stated under "Why cut at 24 and 36 hours": its rows and frauds were counted. (That is how it stood when this was written. Sixteen models were then scored on the test part, each once, on 2026-12-29: see "The one measurement on the test part" in the [milestone 4 progress record](../PROGRESS-m4-evaluation.md).)
5. **Features: the 28 published components and the logarithm of the amount.** The raw time column is used for the split and is not a feature.
6. **Scale with statistics of the training part only.**
7. **Keep the duplicate rows.**

## The data

Verified by loading the file on 2026-12-24; the test `tests/data/test_real_file.py` repeats these checks.

| Fact | Value |
|---|---|
| Rows | 284,807 |
| Frauds | 492 (0.173%) |
| Columns | `Time`, `V1` to `V28`, `Amount`, `Class` |
| Time covered | 172,792 seconds: eight seconds short of 48 hours |
| Row order | Sorted by time |
| Missing values | None |
| Amount | 0 to 25,691.16; median 22 |
| Duplicate rows | 1,081 extra copies in 773 groups; 19 of the extra copies are fraud |

The transactions were made by European cardholders in September 2013. `V1` to `V28` are the output of a principal component analysis that the publishers applied to the original features, which they do not release for confidentiality reasons. `Time` counts seconds from the first transaction in the file; the file does not give the date or the time of day of that first transaction.

The split produces these parts:

| Part | Time range | Rows | Frauds | Fraud rate |
|---|---|---|---|---|
| Train | Hours 0 to 24 | 144,786 | 281 | 0.194% |
| Validation | Hours 24 to 36 | 47,445 | 96 | 0.202% |
| Test | Hours 36 to 48 | 92,576 | 115 | 0.124% |

## Why these choices

**Why not a random split.** A fraud model in use scores transactions made after the ones it learnt from. A random split puts transactions from the same minute, and from the same run of fraud on one card, on both sides. The model is then measured on a past it has partly seen and looks better than it is.

**Why cut at 24 and 36 hours.** Giving training one whole day means the network sees every hour of the daily cycle once. The alternative considered, 60% of the rows for training and 20% each for validation and test, gave validation 57 frauds. The chosen cut gives it 96, which makes the validation measurement less noisy, at the cost of 79 fewer frauds to train on (281 instead of 360).

The frauds in the test part were also counted for both cuts: 115 with the chosen cut and 75 with the alternative. That count is the one thing taken from the test part's labels. It is a property of the split, known before any model existed, and it favours the same cut as the validation count does. No model has been fitted to the test part or scored on it, and the table above and the differing fraud rates noted under Consequences come from the same count. (This paragraph describes the state before milestone 4. On 2026-12-29 sixteen models were each scored once on the test part, and none was fitted to it: see the [milestone 4 progress record](../PROGRESS-m4-evaluation.md).)

**Why the logarithm of the amount.** Amounts are very uneven: the median is 22 and the largest is over 25,000. The logarithm of one plus the amount brings them into a range comparable with the other features.

**Why time is not a feature.** Every validation and test row has a later time than any training row, so the network would be asked about values it has never seen. The time of day does repeat, and adding it as a feature was left as an exercise for the repository author. It was added on 2026-12-25 behind the `--time-of-day` flag, which is off by default, and made no measurable difference on the validation part; the figures are in the [milestone 2 progress record](../PROGRESS-m2-real-data.md).

**Why the duplicates stay.** The file gives no way to tell a recording error from a transaction that really was repeated. Identical rows share a time value, so the split never places copies of one row in two parts, and they cannot leak between training and measurement.

## Consequences

- **Two days is a short history.** Validation covers the first half of the second day and test the second half, so the two parts cover different hours of the day. Their fraud rates differ (0.202% and 0.124%), and a result on one will not transfer exactly to the other.
- **Measurements rest on few frauds.** With 96 frauds in validation, one fraud ranked differently moves the result visibly. Differences of a few hundredths in average precision between two models are within the noise.
- **The published components were computed from all rows.** Each component's mean over the whole file is zero to within rounding (at most 9e-15), while over the first 24 hours alone it is as large as 0.67. The publishers therefore centred the components on the whole file, including the rows used here for validation and test. That is a small leak of future information into the features, and it cannot be undone from the published data.
- **The features cannot be interpreted.** The components are anonymised, so no result can be explained in terms of what a cardholder did.
- **The data is from 2013.** Nothing measured on it says how a model would perform on current card fraud.
- The tests do not need the file. They build small files in the same format, and the six tests that check the facts above are skipped when the real file is absent.

## Licence and attribution

The dataset's page states its licence as "Database: Open Database, Contents: Database Contents", that is the Open Database License with the Database Contents License 1.0. The Open Database License requires attribution, and share-alike for an adapted database that is used publicly. This repository contains neither the file nor any table derived from it; it contains only the code that downloads and reads it.

One of the two download hosts, a third-party upload on Zenodo, labels its copy CC BY 4.0. Its bytes are identical to the other host's copy, and this project follows the licence stated by the dataset's publishers, not the label on a mirror.

The publishers ask for this citation: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, "Calibrating Probability with Undersampling for Unbalanced Classification", IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.

## Sources

- Dataset page: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Open Database License summary: https://opendatacommons.org/licenses/odbl/summary/
- Download hosts: https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv and https://zenodo.org/api/records/7395559/files/creditcard.csv/content
- IEEE-CIS rules: https://www.kaggle.com/competitions/ieee-fraud-detection/rules
- Fraud Detection Handbook data: https://github.com/Fraud-Detection-Handbook/simulated-data-raw
- Sparkov data: https://www.kaggle.com/datasets/kartik2112/fraud-detection

What was verified first-hand and what was not: the row, fraud, time, amount and duplicate figures for the chosen dataset were computed from the downloaded file. The licence wording and the figures for the three other candidates were read from their pages and from secondary sources, and were not recomputed.
