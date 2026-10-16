# Stage 3: Simple baseline results

Measured on October 16, 2026. These are synthetic-data validation results. No final-test transactions were read or scored by the baseline command.

## What was built

- An amount rule: larger payments get higher scores; its threshold is selected on validation data.
- A logistic model: amount plus sine/cosine of time of day, standardized using training data only. Balanced class weights are derived from training labels. All model settings are fixed in `configs/baselines.json`.
- A common evaluator: identical validation rows, threshold-selection rules, metrics, and false-positive limits for both methods.

Training uses 43,617 transactions, including 702 frauds. Validation uses 28,388 transactions: 710 frauds and 27,678 genuine payments. Validation fraud prevalence is 2.5011%.

## Primary comparison: at most 1% validation false positives

The limit means flagging at most 1% of genuine payments, not at most 1% of all payments. Each method's threshold maximizes recall within the limit, breaking ties toward fewer false positives.

| Measurement | Amount rule | Logistic regression |
| --- | ---: | ---: |
| Fraud caught (true positives) | 270 | 273 |
| Fraud missed (false negatives) | 440 | 437 |
| Genuine payments flagged (false positives) | 262 | 266 |
| Genuine payments passed (true negatives) | 27,416 | 27,412 |
| Recall: fraction of fraud caught | 38.03% | 38.45% |
| Precision: fraction of flags actually fraudulent | 50.75% | 50.65% |
| False-positive rate | 0.9466% | 0.9611% |
| Total flags | 532 | 539 |
| Fraction of all payments flagged | 1.8740% | 1.8987% |
| Average precision across thresholds | 0.407859 | 0.407425 |

The amount rule flags `amount >= 167.75` in unspecified simulator monetary units. Logistic regression flags `decision score >= 1.1074580644735639`. This is a model score, not a calibrated probability.

## Tightening the limit

| Maximum false-positive rate | Method | Fraud caught / 710 | Genuine payments flagged | Recall | Precision | Actual false-positive rate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.1% | Amount rule | 233 | 25 | 32.82% | 90.31% | 0.0903% |
| 0.1% | Logistic regression | 233 | 26 | 32.82% | 89.96% | 0.0939% |
| 0.5% | Amount rule | 256 | 137 | 36.06% | 65.14% | 0.4950% |
| 0.5% | Logistic regression | 254 | 138 | 35.77% | 64.80% | 0.4986% |
| 1.0% | Amount rule | 270 | 262 | 38.03% | 50.75% | 0.9466% |
| 1.0% | Logistic regression | 273 | 266 | 38.45% | 50.65% | 0.9611% |

Actual false-positive rates can fall below the limit because scores are discrete or tied, and the tie-break avoids extra false positives that catch no additional fraud. Exact counts and thresholds are in `baseline-results.json`.

## Interpretation

Logistic regression catches three additional fraud cases at the primary limit while flagging four additional genuine payments. The amount rule has slightly higher overall average precision. These results offer little evidence to prefer the more complex method at this stage; retain both as references for historical-feature comparisons.

Increasing the allowed false positives catches more fraud but reduces precision. At the primary limit, both methods still miss over 60% of fraud. Amount and time alone do not describe customer spending changes or compromised-terminal patterns. Those histories are the next experiment, not an implemented capability.

Approximate recall intervals at the primary point are 34.53%-41.65% for the amount rule and 34.94%-42.08% for logistic regression. These Wilson intervals describe binomial count uncertainty only: they do not account for temporal dependence or choosing thresholds on the same sample. No statistical superiority or future false-positive guarantee is claimed.

## Reproduction and checks

Run from the repository in PowerShell after data and split preparation:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\run_baselines.py
```

The command produces ignored local artifacts in `reports/baselines/`:

- `results.json`: settings, versions, split hashes, learned scaling and coefficients, class weights, metrics, thresholds, and approximate rate intervals.
- `validation_scores.csv`: row-level validation scores and labels.
- `logistic_regression.joblib`: fitted scaler/model pipeline, checked by loading it again and comparing validation scores. Only load model files from trusted sources.

The tracked `baseline-results.json` is a reviewed copy of the summary artifact; generated row-level scores and model files remain outside Git. A second run reproduced identical results and validation-score hashes in the same environment.

All 27 tests pass. Checks cover metric counts, tied scores, threshold selection against brute force, no-flags behavior, training-only scaling, forbidden input fields, invalid feature values, label eligibility, split hashes, and running without any test CSV present. The original data and chronological evaluation tests also remain passing.

Threshold selection uses validation outcomes and is therefore retrospective, after those labels mature. This is allowed for model development; it is not a simulation of selecting the threshold before the validation period began. Final generalization will be assessed only after the complete system is frozen.

See [decision 003](decisions/003-simple-baselines.md) for alternatives, reasons, limitations, and implementation references. Synthetic performance does not establish real-world fraud detection quality. No latency measurements or final-test model metrics have been produced.
