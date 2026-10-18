# Regularized XGBoost comparison

Completed October 19, 2026. The two conservative XGBoost candidates did not improve fraud capture over the saved leaf-size-5 weighted forest at the 0.1% validation FPR ceiling. This is evidence about these fixed configurations, not a rejection of the entire boosting model family. The user has now confirmed **at most 0.1% of genuine transactions flagged** as the final false-positive budget. The objective of catching every fraud within that budget is still unmet. See [Decision 017](decisions/017-regularized-boosting-comparison.md), [reviewed JSON](regularized-boosting-results.json), and [continuing progress](optimization-progress.md).

## Fixed comparison

Use the same three chronological windows, all 30 original inputs, seed 42, and zero label delay. Each new model has 500 depth-3 trees, learning rate 0.05, minimum child weight 5, L2 regularization 10, 80% row and column sampling, and maximum leaf update 1. The two variants differ only in positive weighting: 1, or the genuine/fraud count ratio computed from training labels alone. These are conservative starting choices, not a tuned best configuration. There is no evaluation set or early stopping during fitting. All six new fits and validation FPR/recall thresholds froze before new evaluation predictions.

## Primary results

| Model | Fraud caught / 251 | Missed fraud | False alarms / 170,635 genuine | Precision | Recall | F1 | Actual FPR | Mean window AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted forest, leaf 5 | 207 | 44 | 94 | 68.77% | 82.47% | 0.7500 | 0.05509% | 0.8042 |
| XGBoost, unweighted | 199 | 52 | 81 | 71.07% | 79.28% | 0.7495 | 0.04747% | 0.7829 |
| XGBoost, training-ratio weighted | 201 | 50 | 115 | 63.61% | 80.08% | 0.7090 | 0.06740% | 0.7862 |

| Window | Fraud count | Forest caught / false alarms | Unweighted XGBoost | Weighted XGBoost |
| --- | ---: | ---: | ---: | ---: |
| 1 | 119 | 103 / 39 | 97 / 41 | 98 / 48 |
| 2 | 57 | 44 / 21 | 44 / 20 | 44 / 20 |
| 3 | 75 | 60 / 34 | 58 / 20 | 59 / 47 |

All nine primary operating points remain below the confirmed 0.1% evaluation FPR budget. The unweighted candidate trades eight fewer fraud detections for 13 fewer false alarms than the reference. The weighted candidate catches six fewer with 21 more false alarms; it is not a primary improvement. The forest has the highest AP in all three windows. Comparing the three candidates on validation alone chooses the forest in two windows and unweighted XGBoost in one; these decisions were not altered after observing later results.

![Primary performance, validation-full-recall transfer and hindsight limits](regularized-boosting.png)

## High-recall operating points do not satisfy the budget

Thresholds below are chosen from validation fraud scores and applied unchanged. Counts are pooled across disjoint evaluation blocks.

| Validation recall target | Model | Later fraud caught / 251 | False alarms | Actual recall | Actual FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| 90% | Unweighted XGBoost | 234 | 33,213 | 93.23% | 19.46% |
| 90% | Weighted XGBoost | 233 | 22,661 | 92.83% | 13.28% |
| 95% | Unweighted XGBoost | 237 | 47,359 | 94.42% | 27.75% |
| 95% | Weighted XGBoost | 242 | 57,991 | 96.41% | 33.99% |
| 100% | Unweighted XGBoost | 251 | 102,214 | 100% | 59.90% |
| 100% | Weighted XGBoost | 248 | 105,398 | 98.80% | 61.77% |

The weighted candidate misses three evaluation frauds despite validation-full-recall threshold selection, all in Window 3. The unweighted candidate reaches full observed recall, but flags 102,214 genuine payments. Neither is close to the confirmed 0.1% budget. Full recall alone is therefore not evidence of task completion. The 99% and 100% validation thresholds coincide here because of sparse fraud counts.

For hindsight diagnosis only, the lowest evaluation fraud score gives full-evaluation-recall FPRs of 78.79%, 46.39%, and 24.75% for unweighted XGBoost, and 46.72%, 45.90%, and 28.48% for the weighted candidate. These use evaluation labels and are ineligible as chosen operating thresholds. Even these favourable diagnostics are far above 0.1%; a simple threshold change cannot make these fitted rankings meet the joint target.

## Verification and remaining work

Six new fitted candidates and three saved references were compared. Twelve new score vectors and six reference vectors reconciled. Independent confusion/rate checks cover **153 operating points**, including validation and evaluation FPR targets, recall targets, and separately labelled hindsight diagnostics. Actual row identities, model/checkpoint hashes, reference fingerprints, frozen thresholds, class ratios, AP, ROC AUC, and counts matched. The plot was rendered and visually inspected. All 118 local repository tests passed; core frozen dependencies and the original final assessment remain unchanged. Hosted CI was not run.

Keep leaf 5 as the strongest current primary reference; this is a development choice with a small earlier false-alarm gain, not a proven optimum. The next justified experiment is a fixed **higher-capacity boosting comparison**: deeper trees and less aggressive regularization, with the same data/windows and training-only weighting choices, to check whether the conservative settings suppressed rare patterns. Its settings must be declared before new predictions, and subsequent gains remain development evidence on already explored data. The broader objective stays active; 44 frauds are still missed by the strongest current primary reference.

## Reproduce

In the existing Python environment from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps xgboost==3.4.1
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.run_regularized_boosting fit
.\.venv\Scripts\python.exe -m scripts.run_regularized_boosting evaluate
.\.venv\Scripts\python.exe -m scripts.run_regularized_boosting report
```

For a new environment, install `requirements-boosting.txt`. Completed fit checkpoints support resumption. All six new models and validation FPR/recall thresholds freeze before later predictions. Runtime data, models, and scores remain ignored in `reports/regularized-boosting/`. The saved reference, leaf experiment, and original policy are preserved.
