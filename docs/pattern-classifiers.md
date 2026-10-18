# Scaled linear and neural payment-pattern classifiers

Completed October 19, 2026. Neither fixed representation/learner bundle improves fraud capture. The forest remains the primary reference. Both new candidates also breach the confirmed 0.1% FPR ceiling in their first evaluation period. See [Decision 020](decisions/020-scaled-linear-and-neural-patterns.md), [reviewed JSON](pattern-classifiers-results.json), and [optimization progress](optimization-progress.md).

## Representation and fit conditions

The new pipelines drop absolute elapsed `Time`, keep V1–V28, apply `log1p(Amount)`, and normalize from training only. They then fit balanced logistic or neural classifiers. The forest reference keeps its original features. Thus this tests two representation/learner bundles, not a single isolated feature ablation. No resampling or evaluation rows enter fitting.

Logistic regression uses C=1, balanced classes, and up to 1,000 L-BFGS iterations. It stops after 43, 34, and 20 iterations with no recorded warnings. The neural model uses 64/32 ReLU units, balanced training weights, and a fixed 100-epoch Adam budget. It reaches that budget in all three windows and records a convergence warning in each. **The network is not claimed to have converged or to be optimally trained.** The training loss curves and warning texts are retained in the JSON. These results do not rule out all neural or linear configurations.

All six fitted pipelines, validation FPR points, and recall targets were frozen before later predictions. The rows, chronological boundaries, seed, zero-delay assumption, and confirmed 0.1% genuine-payment false-positive budget are preserved.

## Primary results

| Model | Fraud caught / 251 | Missed fraud | False alarms / 170,635 genuine | Recall | Precision | F1 | Pooled FPR | Window budget breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Weighted forest, leaf 5 | 207 | 44 | 94 | 82.47% | 68.77% | 0.7500 | 0.05509% | 0 / 3 |
| Scaled balanced logistic | 176 | 75 | 126 | 70.12% | 58.28% | 0.6365 | 0.07384% | 1 / 3 |
| Scaled balanced neural | 170 | 81 | 86 | 67.73% | 66.41% | 0.6706 | 0.05040% | 1 / 3 |

| Window | Fraud count | Forest caught / false alarms | Logistic | Neural |
| --- | ---: | ---: | ---: | ---: |
| 1 | 119 | 103 / 39 | 92 / 90 | 90 / 58 |
| 2 | 57 | 44 / 21 | 32 / 27 | 27 / 14 |
| 3 | 75 | 60 / 34 | 52 / 9 | 53 / 14 |

Window 1 FPR is 0.15833% for logistic and 0.10204% for neural, both above 0.1%. Their pooled FPRs below 0.1% do not erase these period failures. The forest catches more fraud in every window and has higher AP in each. Mean AP is 0.8042 for the reference, 0.6746 for logistic, and 0.6643 for neural. The validation-only selection rule picks the forest in all three windows.

![Primary results and full-recall costs](pattern-classifiers.png)

## Full-recall policies still fail the joint target

Validation-full-recall thresholds catch 245/251 frauds with 116,799 false alarms (68.45% FPR) for logistic, and 244/251 with 123,651 false alarms (72.47%) for neural. Neither transfers full recall, and both are far beyond the user's false-positive budget. The reference's validation-full-recall policy flags every transaction, which also fails the joint target. All recall targets, counts, actual breaches, and separately labelled hindsight full-recall diagnostics remain in the JSON.

## Verification and next action

Six new fits and three saved references were compared, with 18 score vectors and 153 independently audited operating points. Saved pipelines reproduced validation probabilities after serialization. Source/model/score/transform fingerprints, actual row identities, AP, ROC AUC, confusion rates, and frozen thresholds matched. The model/pattern-audit milestone passed all 128 tests, including leakage checks for scaling, transformations and sample weighting. The figure was rendered and visually inspected. No original policy or final-assessment changes were made.

Keep the forest reference. Before adding further classifiers, compare its original conservative threshold tie-break against genuine-score budget calibration and an order-statistic safety margin. This isolates the decision policy from the score learner and directly addresses the confirmed 0.1% budget. It remains retrospective development on explored scores, not a fresh performance claim. The objective stays active.

## Reproduce

From the repository root with the existing experiment dependencies:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_pattern_classifiers fit
.\.venv\Scripts\python.exe -m scripts.run_pattern_classifiers evaluate
.\.venv\Scripts\python.exe -m scripts.run_pattern_classifiers report
```

Completed checkpoints can resume interrupted fitting. All six new models and validation thresholds freeze before later predictions. Training warnings are retained; a fixed neural epoch budget is not a convergence claim. Runtime reports, models, and scores remain ignored under `reports/pattern-classifiers/`. No prior model or service policy is replaced automatically.
