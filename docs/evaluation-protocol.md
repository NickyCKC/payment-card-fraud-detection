# Chronological evaluation protocol

Protocol version 1 is stored in `configs/evaluation.json`. Dates below refer to simulated, timezone-free time. They are not the project execution dates.

**Assessment status:** Policy v1's final assessment is now complete. See [the final report](final-assessment.md). The final period is already observed; later development cannot present it as a fresh untouched test. The rules below describe the protocol used.

## Timeline

All intervals include their start and exclude their end. Every transaction belongs to exactly one partition.

| Partition | Period in 2026 | Transactions | Fraud labels | Role |
| --- | --- | ---: | ---: | --- |
| Training | January 1 through January 23 | 43,617 | 702 | Fit model and preprocessing |
| Pending before fit | January 24 through January 30 | 13,282 | 350 | Observation history only at initial fitting |
| Validation | January 31 through February 14 | 28,388 | 710 | Compare models and select threshold |
| Label wait | February 15 through February 21 | 13,392 | 317 | History updates; no supervised fitting or tuning |
| Final test | February 22 through March 1 | 15,119 | 375 | Assess the frozen model and threshold |

Exact rule at the training boundary: a transaction strictly before January 31 is eligible if its label is available at or before January 31 midnight. A hypothetical transaction at January 24 midnight is therefore eligible; the generated data contain no transaction at that exact instant.

Counts are structural checks of the partitions. No test predictions, errors, or performance metrics have been inspected. The split dates were chosen by duration rather than searching for favorable test results.

## Label availability

Assume each label, genuine or fraudulent, becomes known exactly seven days after the transaction. This is a simplified experimental assumption, not a claim about banks' investigation times.

The model is fitted once at January 31 midnight. Only mature training labels may be used. The remaining pre-fit transactions can supply unlabeled observation history, but cannot supply supervision at fitting time.

After the validation period ends, wait seven days before choosing the model and threshold. All validation labels are then mature by February 22. Freeze preprocessing, feature definitions, model parameters, and threshold before evaluating final-test predictions. Do not refit using validation or waiting-period labels under this protocol.

Final-test labels may be read for retrospective scoring after they mature; the final day's labels mature by March 9. They must not be used to change the selected system. A poor final result remains a reportable result.

## History available at a decision

For a prediction at time `t`:

- Observation history contains transactions with timestamps strictly less than `t`, including pending-label transactions and transactions in waiting periods.
- Label history additionally requires `transaction_time + 7 days < t`.
- Transactions and label arrivals exactly at `t` are excluded from history. This conservative convention avoids dependence on event-processing order.
- Current and simultaneous transactions cannot update history until after their predictions. Score a group sharing the same timestamp using the same earlier state, then update the state.
- Include past validation/test observations as time advances. Mature past validation/test labels may update predefined fraud-history features, exactly as they would in chronological replay. They may not trigger model refitting, threshold changes, or new feature design.

`history_before` in `scripts/prepare_splits.py` implements a reference filter returning observations and mature labels separately. Stage 4 implements grouped rolling replay in `scripts/history_features.py`, checked against independent history scans. See [history results](history-results.md) for feature definitions and comparisons.

## Inputs and fitting restrictions

The split files retain target labels for later supervised fitting or retrospective measurement, and contain derived `LABEL_AVAILABLE_AT` bookkeeping. This does not make either field a predictor.

- `TX_FRAUD` is the target. `LABEL_AVAILABLE_AT` is bookkeeping only.
- `TX_FRAUD_SCENARIO` is removed from every split output.
- Transaction IDs are keys, not predictors. Customer and terminal IDs identify histories, not numeric magnitudes.
- Decision-time observation fields are timestamp, customer ID, terminal ID, and amount. Later feature builders must use an explicit allowlist, rather than automatically using every CSV column.
- Fit scaling, encoding, imputation, feature selection, class weights, and any resampling using eligible training rows only. Apply frozen transformations to validation and test rows.
- No preprocessing is fitted in Stage 2. Stage 3 must implement these restrictions when it adds models.

## Reproduce and verify

Run in the repository using PowerShell after the data setup:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_splits.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Output goes to ignored `data/splits/`: five CSV files and `manifest.json`, which records protocol, counts, timestamps, and hashes. The input must match the dataset SHA-256 in the config; modified data require an explicitly reviewed protocol revision.

Stage 2 established 17 passing data and evaluation tests. Split checks cover date boundaries, delayed supervision, disjoint complete membership, current/future/simultaneous history exclusion, and missing classes. Two runs produced identical split hashes and manifests. Stage 3 expanded the suite to 27 tests and Stage 4 to 39; see [baseline results](baseline-results.md) and [history results](history-results.md).

## Limitations

There is one temporal holdout, not a rolling multi-period estimate. The final test covers only eight synthetic days. Counts support an initial comparison but do not guarantee narrow uncertainty intervals. Delay is uniform and labels are assumed complete; real labels can be delayed unevenly, wrong, or absent. Future experiments can test other delays and periods, using validation or a new evaluation protocol rather than repeatedly tuning to this final test.
