# Stage 4: Behavioral feature comparison

Measured on October 16, 2026 using the same synthetic training and validation periods as Stage 3. No final-test rows were read or scored.

## Features implemented

| Group | Feature | Meaning at payment time t |
| --- | --- | --- |
| Customer | Count over one day | Payments in [t minus 1 day, t) |
| Customer | Count over seven days | Payments in [t minus 7 days, t) |
| Customer | Mean amount over seven days | Average of those past amounts; zero if absent |
| Customer | Relative amount | Current amount / (1 + past seven-day mean); zero if absent |
| Customer | Gap in hours | Time since last payment, capped at 168; 168 for a new customer |
| Customer | No recent history | One if there are no past seven-day payments, otherwise zero |
| Terminal | Known-label count | Labels arriving in [t minus 14 days, t) |
| Terminal | Known fraud fraction | Frauds divided by all labels in that window; zero if absent |
| Terminal | No known-label history | One if that window contains no known labels, otherwise zero |

Each terminal label's arrival is its transaction time plus seven days. A label arriving exactly at t is excluded. Simultaneous transactions all use earlier history, then update state as a group. Known-label windows are not windows over the most recent 14 days of transactions: the label delay moves the underlying payments further into the past.

Customer and terminal histories use their own entity IDs. IDs and simulator scenario values are not numerical predictors. The nine new features are added to amount and the two existing time-of-day features.

## Validation comparison at the 1% false-positive limit

The same fixed logistic-regression settings and train-only standardization are used for every row below. Thresholds are independently selected on validation data using the existing rule.

| Features | Feature count | Fraud caught / 710 | Genuine payments flagged / 27,678 | Recall | Precision | Actual false-positive rate | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base: amount + time | 3 | 273 | 266 | 38.45% | 50.65% | 0.9611% | 0.407425 |
| Base + customer | 9 | 284 | 271 | 40.00% | 51.17% | 0.9791% | 0.415064 |
| Base + terminal | 6 | 361 | 275 | 50.85% | 56.76% | 0.9936% | 0.461013 |
| Base + customer + terminal | 12 | 372 | 275 | 52.39% | 57.50% | 0.9936% | 0.449841 |

The original amount rule remains a separate reference: 270 frauds caught and 262 genuine payments flagged at this limit, with AP 0.407859. The base logistic variant reproduces the original Stage 3 measurements.

## What the comparison tells us

Customer history alone adds 11 caught frauds over the base model; terminal history alone adds 88. Adding customer information to the terminal variant catches another 11 frauds at the same 275 false positives in this validation period.

The combined model catches 99 more frauds than base logistic regression, while flagging nine more genuine payments. Its recall increases by 13.94 percentage points. It still misses 338 of 710 frauds, so there is substantial room for improvement.

Recommend the combined feature set provisionally because recall at the predeclared 1% limit is the primary selection criterion. Terminal-only has higher average precision, so combined does not dominate across all thresholds. The two models must remain visible in the next comparison rather than describing combined as universally best.

The combined model's approximate recall interval is 48.72%-56.05%. As in Stage 3, rate intervals assume independent binomial observations and do not account for validation threshold selection or temporal dependence. They are descriptive, not a formal significance comparison. Results remain synthetic validation estimates, not final-test or real-payment performance.

## Checks and reproduction

Run these commands in the repository using PowerShell after data and split preparation:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\run_history_experiments.py
```

All 39 tests pass. New checks cover exact window boundaries, simultaneous transactions, delayed label arrivals, future outcomes, unknown entities, incremental/offline agreement, and inclusion of pending-period observations. Randomized reference comparisons use a fixed seed. Hash and label-eligibility checks guard the development inputs.

The command reads only `train.csv`, `pending_before_fit.csv`, `validation.csv`, and the split manifest. It does not open `test.csv` or the post-validation waiting period.

Ignored local artifacts are saved in `reports/history/`:

- `development_features.csv`: ID-indexed features for the development replay.
- `validation_scores.csv`: scores on the same validation rows for each variant.
- Four fitted scaler/model files, checked after saving and reloading.
- `results.json`: configurations, versions, source split hashes, model parameters, all three false-positive operating points, and feature/score hashes.

A second run reproduced identical summaries, feature hashes, and validation-score hashes. A reviewed summary is committed as `docs/history-results.json`.

The grouped incremental interface and offline replay share state-transition logic; a separate scan-based implementation checks the semantics independently. Service integration and persistent state are not implemented yet. See [decision 004](decisions/004-behavioral-features.md) for reasoning and limitations.
