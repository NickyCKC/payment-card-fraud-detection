# Decision 014: Check the three fixed candidates across expanding windows

## Problem and alternatives

The [shared benchmark](../common-benchmark.md) found an operating trade-off: gradient boosting produced fewer false alarms and faster predictions, while forests caught more fraud at the primary validation ceiling. One split cannot show whether this pattern persists. Alternatives include searching more hyperparameters, varying only random seeds, fixed-width rolling training, or advancing through time with expanding training. Choose expanding training to compare all three unchanged candidates under repeated chronological conditions.

## Choices fixed before fitting

- Use the same fingerprinted original Worldline/ULB CSV, same 30 inputs, seed 42, and **zero label delay**. Reuse the candidate and SMOTE configurations from `configs/common_benchmark.json`; do not edit or overwrite the completed benchmark or frozen v1 policy.
- Fix three rank-based windows: train 0–30%, validate 30–40%, evaluate 40–60%; train 0–50%, validate 50–60%, evaluate 60–80%; train 0–70%, validate 70–80%, evaluate 80–100%. Move each boundary to the beginning of its complete timestamp group. These are transaction fractions, not equal clock durations. Each model gets identical rows within its window.
- Evaluation blocks do not overlap, so confusion counts can be added without double counting payments. Training expands and may include an earlier window's evaluation transactions once they are historical. Their labels are immediately available under the explicitly requested zero-delay assumption. Validation periods can likewise overlap earlier evaluation periods across windows. This models sequential refitting; windows are not independent trials.
- Nine fixed fits, three per window. Training-only SMOTE, no scaling (matching the source configuration), four forest fit workers; one thread and forest `n_jobs=1` when scoring. No hyperparameter search or latency rerun; the [existing timing comparison](../common-benchmark.md) already measured these candidate configurations.
- Primary validation false-positive ceiling remains 0.1%; retain 0.01%, 0.5%, and 1% as secondary descriptive ceilings. Maximize validation recall within the ceiling, then fewer false alarms and higher threshold. Recommend a candidate within each window using validation recall, fewer false alarms, then original candidate order.
- Save and verify each completed fit. Freeze **all nine models and all validation thresholds before any evaluation predictions**. Apply thresholds unchanged even when evaluation false-positive rates breach the validation ceiling. Do not choose or alter later fits after seeing earlier evaluation results.
- Report per-window counts, precision, recall, F1, average precision, and actual FPR. Add confusion counts for pooled primary metrics; do not average precision values and call that overall precision. Report mean window AP as a descriptive mean, not pooled AP: different fitted models' probability scores need not be calibrated comparably across windows.

## Limits and next use

This is further development on a public two-day dataset already inspected. It is not three independent datasets or an untouched final assessment. Training size and fraud mix change over time; therefore differences across windows cannot be attributed solely to drift. A single seed does not characterize training variability. The study can show whether a pattern repeats under these conditions, not establish production suitability or a statistically significant winner. Source, data, dependencies, windows, models, and saved scores are fingerprinted. Results and checks will be recorded in the [temporal benchmark report](../temporal-common-benchmark.md). No candidate is automatically promoted to the original service.

## Outcome

All nine fixed fits completed and were frozen before evaluation. Across 170,886 distinct evaluation payments, including 251 frauds, the weighted forest caught 207 frauds with 98 false alarms (F1 0.7446), boosting 203 with 126 (F1 0.7000), and SMOTE 202 with 112 (F1 0.7150). The weighted forest matched or exceeded boosting's recall and had fewer false alarms in every primary evaluation window. Its primary F1 was best in two windows; SMOTE was best in one. Boosting breached the primary FPR ceiling slightly in Window 1. At the secondary 1% ceiling, the weighted forest failed materially in Window 1 with a 4.02% evaluation FPR, so the primary improvement does not generalize to every threshold.

Prioritize the weighted forest as the next development candidate, retaining boosting as the prior latency reference. No frozen service change. Eighteen score vectors and 72 operating points reconciled; all 100 repository tests passed. The original completed final assessment was not invoked.
