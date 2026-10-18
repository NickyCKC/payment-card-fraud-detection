# Three-window original-data comparison

Completed October 18, 2026. The **class-weighted random forest was the most consistent candidate at the primary operating setting**: it matched or exceeded boosting's recall and generated fewer false alarms in every evaluation window. This updates the earlier single-split preference for boosting. The forest's performance at other thresholds and its prediction cost still matter; no candidate has been promoted to the original service. See [Decision 014](decisions/014-expanding-original-data-windows.md) for the predeclared protocol and [reviewed JSON](temporal-common-benchmark-results.json) for exact values and fingerprints.

The first window trains on the earliest 30% of transactions, validates on the next 10%, and evaluates on the next 20%. The following windows expand training to 50% and 70%, each followed by 10% validation and 20% evaluation. Evaluation rows do not overlap. Every boundary preserves complete timestamp groups. There is **no simulated label delay**.

## What was fixed

Reuse the three candidates, seed 42, original 30 features, source dataset fingerprint, and training-only SMOTE configuration from the [shared benchmark](common-benchmark.md). The forest uses 300 trees; “class-weighted” means ordinary scikit-learn `RandomForestClassifier(class_weight='balanced')`, not a different balanced-forest algorithm. SMOTE uses full balancing and five neighbors on unscaled training features, matching the reproduced source settings. It may generate implausible transactions, and distances may be dominated by `Time` and `Amount`; these limitations were retained rather than silently changing the method. Data and author attribution remain in [third-party notices](../THIRD_PARTY_NOTICES.md).

All nine fits and validation thresholds were saved and frozen before any evaluation predictions. The primary setting maximizes validation recall while limiting validation false-positive rate to **0.1%**, then minimizes false alarms. It is a ceiling, not a requirement to spend an identical number of false alarms. The decision uses `probability >= threshold`. Each window has a separate trained model and validation threshold; thresholds are never retuned on evaluation rows.

| Window | Training rows / fraud | Validation rows / fraud | Evaluation rows / fraud | Evaluation time, seconds from dataset start |
| --- | ---: | ---: | ---: | --- |
| 1 | 85,439 / 204 | 28,482 / 37 | 56,961 / 119 | 73,261–120,395 |
| 2 | 142,403 / 269 | 28,479 / 91 | 56,963 / 57 | 120,396–145,247 |
| 3 | 199,364 / 384 | 28,481 / 33 | 56,962 / 75 | 145,248–172,792 |

Training expands from the start of the dataset. Earlier evaluation rows can become historical training or validation rows in a later window under the zero-delay assumption. Evaluation blocks themselves are disjoint: **170,886 distinct payments, including 251 frauds and 170,635 genuine payments**. These are transaction-rank partitions, not equal-duration clock periods.

## Per-window results at the primary setting

| Window | Model | Fraud caught | False alarms | Precision | Recall | F1 | Actual FPR | AP |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Gradient boosting | 100 / 119 | 57 | 63.69% | 84.03% | 0.7246 | 0.10028% | 0.8175 |
| 1 | Class-weighted forest | 103 / 119 | 51 | 66.88% | 86.55% | 0.7546 | 0.08972% | 0.7869 |
| 1 | SMOTE forest | 98 / 119 | 34 | 74.24% | 82.35% | 0.7809 | 0.05981% | 0.7399 |
| 2 | Gradient boosting | 44 / 57 | 23 | 65.67% | 77.19% | 0.7097 | 0.04042% | 0.7414 |
| 2 | Class-weighted forest | 44 / 57 | 19 | 69.84% | 77.19% | 0.7333 | 0.03339% | 0.7655 |
| 2 | SMOTE forest | 44 / 57 | 22 | 66.67% | 77.19% | 0.7154 | 0.03866% | 0.7578 |
| 3 | Gradient boosting | 59 / 75 | 46 | 56.19% | 78.67% | 0.6556 | 0.08086% | 0.8103 |
| 3 | Class-weighted forest | 60 / 75 | 28 | 68.18% | 80.00% | 0.7362 | 0.04922% | 0.8261 |
| 3 | SMOTE forest | 60 / 75 | 56 | 51.72% | 80.00% | 0.6283 | 0.09844% | 0.8125 |

FPR divides false alarms by genuine payments. AP is average precision across thresholds, not precision at the chosen threshold. Boosting slightly breaches the primary ceiling in Window 1: 57 false alarms out of 56,842 genuine payments, or 0.10028%, against a 0.1% validation ceiling. Both forests remain below it in all three primary evaluations. This breach is preserved rather than repaired using observed evaluation outcomes.

![Recall, precision, average precision, and false-positive rate across the three evaluation windows](temporal-common-benchmark.png)

## Combined counts across non-overlapping evaluation blocks

| Model | Fraud caught / 251 | Missed fraud | False alarms | Pooled precision | Pooled recall | Pooled F1 | Pooled FPR | Primary FPR breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient boosting | 203 | 48 | 126 | 61.70% | 80.88% | 0.7000 | 0.07384% | 1 / 3 |
| Class-weighted forest | 207 | 44 | 98 | 67.87% | 82.47% | 0.7446 | 0.05743% | 0 / 3 |
| SMOTE forest | 202 | 49 | 112 | 64.33% | 80.48% | 0.7150 | 0.06564% | 0 / 3 |

These metrics are computed by adding confusion counts, not averaging per-window precision or F1. Each row describes a sequence of three refitted models using its own validation-selected thresholds, not a single model trained once. A pooled FPR below the ceiling does not erase an individual-window breach.

The weighted forest catches a net four more frauds with 28 fewer false alarms than boosting, and a net five more with 14 fewer false alarms than SMOTE. It has better primary F1 than boosting in all three windows, and the highest F1 of all three in Windows 2 and 3. Its F1 ranges from 0.7333 to 0.7546, versus 0.6556–0.7246 for boosting and 0.6283–0.7809 for SMOTE. SMOTE has the highest F1 in Window 1 but does not show a repeatable overall advantage here.

Mean window AP is 0.7897 for boosting, 0.7928 for the weighted forest, and 0.7701 for SMOTE. The weighted forest wins AP in two windows; boosting wins in one. The mean AP difference between the weighted forest and boosting is small and does not establish statistical superiority. Raw scores from separately fitted models are not pooled for AP because their scales need not be comparably calibrated.

## Validation decisions and secondary limits

The validation-only choice was SMOTE in Window 1 (all caught 29/37; false alarms 0 versus weighted forest 1 and boosting 4), weighted forest in Window 2 (80/91 versus 76/91 for the others), and boosting in Window 3 (28/33 versus 27/33 for both forests). These choices were frozen and remain recorded. The evaluation comparison is descriptive; no per-window choice was changed after seeing later results.

Secondary ceilings were fixed before fitting. All threshold-specific counts and metrics are retained in the reviewed JSON. Evaluation FPR breaches were:

| Validation FPR ceiling | Boosting breaches | Weighted forest breaches | SMOTE forest breaches |
| --- | ---: | ---: | ---: |
| 0.01% | 2 / 3 | 1 / 3 | 1 / 3 |
| 0.1%, primary | 1 / 3 | 0 / 3 | 0 / 3 |
| 0.5% | 0 / 3 | 0 / 3 | 0 / 3 |
| 1% | 0 / 3 | 1 / 3 | 0 / 3 |

The weighted forest's Window 1 threshold at the **secondary 1% ceiling** catches 110/119 frauds but flags 2,285 genuine payments, a **4.02% evaluation FPR**. This is a material failure at that operating point even though its primary setting performed well. A validation ceiling does not guarantee the same future rate, and this result prevents interpreting the forest as reliable at every threshold. No secondary threshold was used to replace the primary policy after observing results.

## Interpretation and verification

Prioritize the **class-weighted forest for further development**, while retaining boosting as the existing latency reference. The earlier single-split preference for boosting did not persist under this protocol. This is a development recommendation based on the observed cross-window evidence; it is not an untouched final estimate or a service-policy change. The previous latency measurements apply to the previous fitted models; prediction time was not remeasured for these nine fits, whose tree structures can differ with training data.

All **18 saved score vectors** were reconciled against their exact row identities and labels. Every model in a window uses the same rows; evaluation rows are unique across windows. Model, score, checkpoint, dataset, configuration, source, dependency, and split hashes were verified. An additional scikit-learn audit independently checked confusion counts, precision, recall, F1, and FPR for **72 operating points**. Summary counts, AP, ROC AUC, Wilson intervals, unchanged thresholds, and validation decisions reproduced the recorded values. The chart was rendered and visually inspected. All 100 repository checks passed, including seven new tests for grouped boundaries, unique evaluation rows, invalid protocols, pooled counts, all-fits freezing/resumption, evaluation without retuning, and checkpoint tampering. The original policy was verified; its final assessment was not rerun.

These are three related periods from one two-day dataset, with one seed and changing training sizes, fraud prevalence, and time distributions. Validation fraud counts range from 33 to 91, so a few cases can alter the selected threshold or model. Windows are not independent, and neither pooled counts nor marginal confidence intervals establish a statistically significant paired improvement. The data has already been explored. Performance here does not establish future-month or real-payment effectiveness. Immediate label availability remains an explicit experimental assumption.

## Reproduce or inspect

From the repository root in PowerShell, with the existing optional experiment dependencies installed:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_temporal_common_benchmark fit
.\.venv\Scripts\python.exe -m scripts.run_temporal_common_benchmark evaluate
.\.venv\Scripts\python.exe -m scripts.report_temporal_common_benchmark
```

The `fit` phase supports resumption: completed model checkpoints are verified and skipped. All nine models and validation thresholds are frozen in `reports/temporal-common-benchmark/freeze.json` before evaluation can start. Evaluation is guarded against repetition. Runtime reports, data, row-level scores, and model files remain ignored. The previous shared benchmark and original frozen policy are preserved.

Expect the reporting command to reconcile 18 score vectors and independently check 72 operating points. To intentionally reproduce into a separate runtime directory, pass the same new `--output reports/temporal-common-another-run` to all three commands. Keep the original run. Use the existing Python 3.13 environment and `requirements-experiments.txt`; the original `data/external/creditcard.csv` is the same fingerprinted dataset acquired for the [notebook reproduction](notebook-reproduction.md).
