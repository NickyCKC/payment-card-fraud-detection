# Weighted forest leaf-size experiment

Completed October 19, 2026. Compare new leaf sizes 5 and 20 against the verified saved leaf-size-1 forest across the same three chronological windows, with no label delay. Leaf size 5 reduces pooled primary false alarms from 98 to 94, **but all three variants still catch 207/251 frauds**. The full-recall/low-false-positive objective remains unmet. See [Decision 016](decisions/016-forest-leaf-size-and-recall-targets.md), [reviewed JSON](forest-leaf-experiment-results.json), and [optimization progress](optimization-progress.md).

## Primary comparison

Only minimum leaf size changes; 300 trees, seed, class weighting, features, data, and windows remain fixed. Each model has its own validation-selected threshold under the existing 0.1% FPR ceiling. The saved reference is verified and reused rather than refitted. New models and thresholds were frozen before new evaluation predictions.

| Model | Fraud caught / 251 | Missed fraud | False alarms | Precision | Recall | F1 | Actual FPR | Mean window AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Leaf 1, saved reference | 207 | 44 | 98 | 67.87% | 82.47% | 0.7446 | 0.05743% | 0.7928 |
| Leaf 5 | 207 | 44 | 94 | 68.77% | 82.47% | 0.7500 | 0.05509% | 0.8042 |
| Leaf 20 | 207 | 44 | 106 | 66.13% | 82.47% | 0.7340 | 0.06212% | 0.7998 |

| Window | Fraud count | Leaf 1 caught / false alarms | Leaf 5 caught / false alarms | Leaf 20 caught / false alarms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 119 | 103 / 51 | 103 / 39 | 103 / 41 |
| 2 | 57 | 44 / 19 | 44 / 21 | 44 / 16 |
| 3 | 75 | 60 / 28 | 60 / 34 | 60 / 49 |

All primary evaluation FPRs stay below 0.1%. Leaf 5's pooled improvement is small and comes from Window 1; its false alarms increase in Windows 2 and 3. Leaf 20 is best in Window 2, while the original reference is best in Window 3. There is no consistent reduction in missed fraud. Validation-only comparison across the three candidates selects leaf 5 in two windows and leaf 20 in one; no choice was changed after observing evaluation.

![Primary performance and the full-recall gap](forest-leaf-experiment.png)

## What does higher recall cost?

Choose the highest threshold attaining each target on validation, then apply it unchanged to later evaluation rows. The following are summed counts across disjoint evaluation blocks, not averages of window precision.

| Validation recall target | Model | Later fraud caught / 251 | False alarms / 170,635 genuine | Actual recall | Actual FPR |
| --- | --- | ---: | ---: | ---: | ---: |
| 90% | Leaf 1 | 235 | 62,565 | 93.63% | 36.67% |
| 90% | Leaf 5 | 233 | 58,631 | 92.83% | 34.36% |
| 90% | Leaf 20 | 232 | 26,030 | 92.43% | 15.25% |
| 95% | Leaf 1 | 247 | 119,484 | 98.41% | 70.02% |
| 95% | Leaf 5 | 245 | 116,285 | 97.61% | 68.15% |
| 95% | Leaf 20 | 240 | 46,632 | 95.62% | 27.33% |
| 99% or 100% | All three, individually | 251 | 170,635 | 100% | **100%** |

The last row is not a useful fraud solution: every genuine payment is flagged as well. Each validation set has at least one zero-score fraud under these fitted forests, so the full-recall threshold is zero. The sparse validation fraud counts also make the 99% target coincide with 100%. Pooled recall at a target can hide failures in individual periods; exact per-window outcomes are in the JSON. These are not business-approved operating points.

Extra reference recall thresholds are reconstructed from saved validation scores only; its evaluation predictions were already observed in the earlier experiment. The six new models' recall thresholds were explicitly frozen before their evaluation predictions. No evaluation labels select a deployable threshold here.

## Hindsight diagnostic: can the fitted ranking separate every evaluation fraud?

For diagnosis only, take the minimum fraudulent evaluation score as an inclusive threshold. This uses evaluation labels and must not be advertised as an eligible policy, newly validated performance, or a future guarantee.

| Window | Leaf 1 minimum FPR for full recall | Leaf 5 | Leaf 20 |
| --- | ---: | ---: | ---: |
| 1 | 100% | 100% | 55.22% |
| 2 | 100% | 45.44% | 64.36% |
| 3 | 100% | 100% | 44.70% |

Leaf 20 gives all evaluation frauds positive scores and improves this hindsight ranking limit, but catching all of them would still flag roughly 45–64% of genuine payments in individual windows. It therefore does not meet the objective even under this favourable diagnostic. Larger leaves alone do not solve the shared hard misses or justify repeatedly lowering thresholds.

## Evidence and next action

Six new fits completed, with three original fitted references reused. Twelve new score vectors and six reference vectors were reconciled, with **153 operating points independently checked** (102 new and 51 reference). Counts, rates, F1, AP, ROC AUC, Wilson intervals, row identities, source/data/dependency fingerprints, and frozen thresholds matched. All 114 project tests passed. The chart was rendered and visually inspected, including explicit labelling that 100% recall also flags every genuine payment. The original policy verified and its final evaluator was not invoked.

Keep leaf 5 as a modest primary development alternative, not a completed solution. The next action is a fixed, regularized boosting comparison to test whether a different learning method ranks the shared misses better. The continuing goal remains active. These are development experiments on already examined two-day public data, with one seed; broader generalization remains unverified.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_leaf_experiment fit
.\.venv\Scripts\python.exe -m scripts.run_forest_leaf_experiment evaluate
.\.venv\Scripts\python.exe -m scripts.report_forest_leaf_experiment
```

Repeat `fit` after an interruption to verify and skip completed checkpoints. Once all six fits are frozen, proceed to `evaluate`. Evaluation is guarded against repeating. Runtime artifacts remain ignored in `reports/forest-leaf-experiment/`. The baseline and original policy are preserved.
