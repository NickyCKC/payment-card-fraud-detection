# Higher-capacity XGBoost comparison

Completed October 19, 2026. The fixed higher-capacity bundle did **not** improve fraud capture. Both weighting variants catch 195/251 frauds with 79 false alarms at their validation-selected primary operating points; the saved leaf-5 forest catches 207 with 94. The objective remains unmet. See [Decision 018](decisions/018-higher-capacity-boosting.md), [reviewed JSON](flexible-boosting-results.json), and [continuing progress](optimization-progress.md).

## Primary results under the confirmed 0.1% budget

Only the three declared capacity parameters change from the earlier conservative setup: depth 6, minimum child weight 1, L2 regularization 1. Retain 500 trees, learning rate 0.05, seed 42, row/feature sampling, and the two weighting choices. All six new fits and validation thresholds freeze before new later predictions. The forest is an already observed, verified reference.

| Model | Fraud caught / 251 | Missed fraud | False alarms / 170,635 genuine | Recall | Precision | F1 | Actual FPR | Mean window AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted forest, leaf 5 | 207 | 44 | 94 | 82.47% | 68.77% | 0.7500 | 0.05509% | 0.8042 |
| Depth-6 XGBoost, unweighted | 195 | 56 | 79 | 77.69% | 71.17% | 0.7429 | 0.04630% | 0.7902 |
| Depth-6 XGBoost, weighted | 195 | 56 | 79 | 77.69% | 71.17% | 0.7429 | 0.04630% | 0.7892 |

The weighting variants have equal pooled counts, not identical score vectors or per-window false alarms. Both are below the confirmed 0.1% FPR ceiling in every primary evaluation period, but catch 12 fewer frauds than the reference. Mean AP remains below the forest. This gives no basis to promote either configuration.

| Window | Fraud count | Forest caught / false alarms | Unweighted depth 6 | Weighted depth 6 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 119 | 103 / 39 | 94 / 45 | 94 / 30 |
| 2 | 57 | 44 / 21 | 44 / 18 | 44 / 22 |
| 3 | 75 | 60 / 34 | 57 / 16 | 57 / 27 |

![Primary operating points and the full-recall gap](flexible-boosting.png)

## Full recall remains far outside the budget

Validation-full-recall thresholds catch all 251 observed evaluation frauds, but generate 127,311 false alarms (74.61% FPR) for unweighted depth 6, and 99,696 (58.43%) for the weighted version. These are not acceptable solutions under the user's 0.1% budget.

Even hindsight thresholds using evaluation labels require individual-window FPRs of 46.98%, 52.62%, and 33.92% for the unweighted candidate, and 37.60%, 37.56%, and 22.27% for the weighted candidate. These are diagnostics, not eligible policies, and remain far outside the target. The complete validation-frozen 90%, 95%, 99%, and 100% recall trade-offs are in the JSON.

## Verification and next action

Six new fits and three reused reference models were compared. Twelve new score vectors and six reference vectors reconciled; 153 operating points independently checked. Actual row identities, fingerprints, AP, ROC AUC, Wilson intervals, confusion totals, and unchanged thresholds reproduced. The 118-test repository suite passed at the model milestone. The plot was rendered and visually inspected. The original model and completed final assessment were preserved.

The next action is the [feature-pattern audit](feature-pattern-audit.md) and [scaled linear/neural representation test](pattern-classifiers.md). A further near-identical tree search has weak support. These results are development evidence from one explored two-day dataset, not proof that all boosting configurations fail or a fresh final evaluation.

## Reproduce

From the repository root with `requirements-boosting.txt` installed:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_flexible_boosting fit
.\.venv\Scripts\python.exe -m scripts.run_flexible_boosting evaluate
.\.venv\Scripts\python.exe -m scripts.run_flexible_boosting report
```

Verified completed checkpoints are skipped when resuming `fit`. All six new fits and their validation operating points freeze before later predictions. Reports, models, and score vectors remain ignored under `reports/flexible-boosting/`. The original service and all earlier experiments remain intact.
