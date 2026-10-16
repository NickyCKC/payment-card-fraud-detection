# Stage 5: Model comparison, prediction latency, and validation errors

Measured on October 16, 2026. All models use the same eligible training and validation transactions, seven-day delayed-label assumptions, and feature definitions. These are synthetic validation estimates, not final-test results.

## Detection at the primary 1% false-positive limit

| Model | Fraud caught / 710 | Genuine payments flagged / 27,678 | Recall | Precision | Actual false-positive rate | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Amount rule | 270 | 262 | 38.03% | 50.75% | 0.9466% | 0.407859 |
| Logistic, terminal features | 361 | 275 | 50.85% | 56.76% | 0.9936% | 0.461013 |
| Logistic, combined features | 372 | 275 | 52.39% | 57.50% | 0.9936% | 0.449841 |
| Shallow decision tree | 416 | 204 | 58.59% | 67.10% | 0.7370% | 0.572033 |
| Random forest | 391 | 276 | 55.07% | 58.62% | 0.9972% | 0.589072 |
| Gradient boosting | 436 | 276 | 61.41% | 61.24% | 0.9972% | 0.612316 |

The amount rule uses amount only. The terminal logistic model uses amount/time plus terminal history. All other candidates use the 12 combined features. The comparison has five supervised fits with fixed settings; it does not search parameters. See `configs/model_comparison.json` for exact settings and [decision 005](decisions/005-model-comparison.md) for reasons.

## Recommendation and trade-offs

Carry gradient boosting into Stage 6 because it leads the predeclared recall objective. Compared with combined logistic regression, it catches 64 additional frauds for one additional genuine payment flagged in this validation period. It still misses 274 frauds. Its approximate Wilson recall interval is 57.78%-64.92%; this does not account for temporal dependence or model/threshold selection.

Keep the shallow tree visible as an alternative. It catches 20 fewer frauds than boosting but flags 72 fewer genuine payments, has higher precision, and predicts faster in this benchmark. Its discrete leaf scores mean another threshold can cause a jump in false positives, so its selected point does not consume the full limit. No measured customer costs or latency deadline have been supplied to establish which trade-off is operationally preferable.

The forest has better average precision than the shallow tree but lower recall at the chosen limit and higher prediction cost. It is not selected under this experiment's objective. These results concern the specific fixed configurations, not universal rankings of model families.

The selected boosting threshold is `score >= 0.8649648578340251`. Its score comes from the classifier output but has not been calibrated; do not present it as an 86% real-world fraud probability. A decision-policy artifact and final-test run remain Stage 6 work.

## Prediction latency

The table shows the first benchmark run. Values are milliseconds **per prediction call**, with features already calculated. For batch size 128, a call scores all 128 rows; it is not a per-payment latency percentile.

| Model | Batch 1 p50 | Batch 1 p95 | Batch 128 p50 | Batch 128 p95 |
| --- | ---: | ---: | ---: | ---: |
| Amount rule | 0.0002 | 0.0003 | 0.0002 | 0.0003 |
| Logistic, terminal | 0.1714 | 0.3137 | 0.2218 | 0.5430 |
| Logistic, combined | 0.1730 | 0.3103 | 0.1742 | 0.2103 |
| Shallow tree | 0.0513 | 0.0622 | 0.0527 | 0.0619 |
| Random forest | 3.2745 | 6.0454 | 4.2611 | 4.8951 |
| Gradient boosting | 0.4763 | 0.6345 | 0.8543 | 1.3556 |

p50 is the median; p95 is the duration at or below which 95% of measured calls fall. Each candidate has 300 timed single-row calls and 90 batch calls, spread across three rounds, with 20 warm-ups per batch size per round. Inputs use identical seeded row selections; candidate order is randomized each round.

Hardware: Windows 11, AMD64 architecture, Intel64 Family 6 Model 154 Stepping 3, 20 logical CPUs available. Prediction and fitting are limited to one computation thread; forest jobs are also one. Python 3.13.14, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1. The summary records active BLAS/OpenMP thread counts.

Logistic timing includes scaling. The amount rule returns a view of the numeric amount column, so its tiny duration mostly represents Python/array-access overhead. All measurements exclude thresholding, feature history, API/network, loading, and serialization. The machine was not isolated or pinned to a fixed CPU frequency. Repeat timings vary; none establishes full-service latency or a service-level guarantee.

## What the validation errors show

At the selected gradient-boosting threshold:

- Payments below 50 simulator monetary units: caught 89 of 213 frauds (41.78%); missed 124.
- Payments from 50 to below 150: caught 88 of 209 (42.11%); missed 121.
- Payments of 150 or more: caught 259 of 288 (89.93%); missed 29. The genuine-payment false-positive rate in this group is 7.75%, well above the aggregate rate.
- Terminals with no mature labels: caught 4 of 11 frauds. The small denominator limits conclusions about this group.
- Customers with no recent history account for only one validation fraud, which was missed; this is too little evidence to estimate performance reliably.
- Daily recall ranges from 51.22% to 69.57%. Daily false-positive rates range from 0.54% to 1.35%, despite the aggregate rate being below 1%.

Selected high-score false alarms include genuine payments at terminals with high known historical fraud fractions. Selected low-score missed frauds include modest payments with no known terminal fraud. These are observations from inspected examples, not causal feature attributions.

The analysis identifies weak areas without changing parameters or thresholds after inspection. A future investigation could consider richer histories or alternative objectives, using validation or a new protocol; this stage does not perform that extra tuning.

## Reproduce and inspect

Run from the repository in PowerShell after data and split preparation:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\compare_models.py
```

All 43 tests pass, including the previous data/history checks and new checks for model scoring, the selection rule, error-count reconciliation, row alignment, and benchmark sampling/call counts.

Generated artifacts stay in ignored `reports/model-comparison/`: fitted models, row-level validation scores, local error examples, `results.json`, `error_summary.json`, and `latency.json`. Tracked reviewed summaries are `docs/model-comparison-results.json`, `docs/validation-errors.json`, and `docs/prediction-latency.json`.

Two full runs produced identical prediction hashes, detection metrics, and error summaries. Latency is measured separately and is expected to vary. The existing amount and logistic validation measurements were reproduced. No final-test rows were read; final assessment and approve/review policy remain pending.
