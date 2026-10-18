# Shared chronological card-fraud benchmark

Completed October 18, 2026. Three fixed candidates were trained on identical chronological partitions of the original card dataset, **without simulated label delay**. All thresholds were frozen on validation before later-block prediction. Gradient boosting remains the validation-selected development baseline; the forests expose useful recall/false-alarm trade-offs. See [Decision 013](decisions/013-common-original-data-benchmark.md) for the predeclared protocol and [reviewed JSON](common-benchmark-results.json) for exact values and fingerprints.

Subsequent [three-window testing](temporal-common-benchmark.md) found the class-weighted forest more consistent at the primary operating setting and made it the next development priority. The original experiment and its validation-selected decision below remain unchanged as historical evidence.

## What is held constant

All three candidates see the same original Worldline/ULB card transactions and the same 30 inputs. The label is `Class`; no identifier or label is a feature. The chronological boundaries preserve complete `Time` groups. Class counts were inspected during fitting, but no later-block prediction results were used to choose models or thresholds.

| Partition | Rows | Fraud | Genuine | Time, seconds from dataset start |
| --- | ---: | ---: | ---: | --- |
| Training | 170,882 | 360 | 170,522 | 0–120,395 |
| Validation | 56,963 | 57 | 56,906 | 120,396–145,247 |
| Later development evaluation | 56,962 | 75 | 56,887 | 145,248–172,792 |

SMOTE expands only the training set to 341,044 rows: 170,522 genuine and 170,522 fraud, including 170,162 generated minority-class rows. Validation and evaluation preserve their original class proportions. The “balanced forest” is an ordinary scikit-learn random forest with `class_weight='balanced'`, not imbalanced-learn's separate `BalancedRandomForestClassifier` algorithm.

The histogram gradient boosting settings come from our existing comparison. The forest and SMOTE settings come from the [Dobal notebook reproduction](kaggle-community-survey.md). Keeping configurations fixed makes this a comparison of specific methods; it does not find each model family's best settings. The original data and authors are attributed in [third-party notices](../THIRD_PARTY_NOTICES.md).

The primary setting permits up to 0.1% of genuine validation payments to be flagged. It is a **ceiling**, not an instruction to force all models to spend the same number of false alarms. Among qualifying thresholds, choose the one catching the most fraud, then the fewest false alarms. This can leave some of the allowance unused. Thresholds remain unchanged on the later block, whose false-alarm rates may exceed that ceiling.

Recall means the fraction of fraud caught. Precision means the fraction of alerts that are actually fraud. F1 combines precision and recall. Average precision (AP) summarizes ranking quality across thresholds; it is distinct from any single operating point. False-positive rate divides false alarms by all genuine payments, not all alerts. Overall accuracy is not used to select a model.

## Primary results: validation limit of 0.1%

| Model | Frozen probability threshold | Validation fraud caught / 57 | Validation false alarms | Validation recall | Validation FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Histogram gradient boosting | 0.4902237768423422 | 45 | 18 | 78.95% | 0.0316% |
| Class-weighted random forest | 0.06333333333333334 | 45 | 50 | 78.95% | 0.0879% |
| SMOTE random forest | 0.19333333333333333 | 44 | 23 | 77.19% | 0.0404% |

The predeclared validation rule chooses gradient boosting: tied best recall with fewer false alarms. Its later-block result is reported alongside both alternatives, without selecting another model using the later outcomes.

| Model | Later fraud caught / 75 | Missed fraud | False alarms / 56,887 genuine | Precision | Recall | F1 | Actual FPR | AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Histogram gradient boosting | 58 | 17 | 17 | 77.33% | 77.33% | 0.7733 | 0.0299% | 0.7990 |
| Class-weighted random forest | 62 | 13 | 49 | 55.86% | 82.67% | 0.6667 | 0.0861% | 0.8243 |
| SMOTE random forest | 60 | 15 | 30 | 66.67% | 80.00% | 0.7273 | 0.0527% | 0.8116 |

![Detection and actual false-positive rates at validation-frozen primary thresholds](common-benchmark.png)

All three later-block false-positive rates remain below the primary 0.1% ceiling. Gradient boosting has the highest primary F1 and precision and the fewest false alarms. The weighted forest catches a net four more frauds with 32 more false alarms and has the highest AP. SMOTE catches a net two more frauds than boosting with 13 more false alarms. Neither alternative is an unqualified improvement: the preferred operating point depends on alert capacity and the relative cost of missed fraud and false alarms, which are not known here. Class weighting and SMOTE change score distributions; their probability thresholds are not interchangeable or evidence of calibrated fraud probabilities.

## Other predeclared limits

Each cell shows **later fraud caught / false alarms**, using that model's separate validation-frozen threshold for the indicated limit.

| Validation FPR ceiling | Gradient boosting | Weighted forest | SMOTE forest |
| --- | ---: | ---: | ---: |
| 0.01% | 55 / 10 | 57 / 8 | 56 / 5 |
| 0.1%, primary | 58 / 17 | 62 / 49 | 60 / 30 |
| 0.5% | 63 / 183 | 65 / 174 | 64 / 152 |
| 1% | 65 / 272 | 65 / 174 | 65 / 306 |

At the strict 0.01% setting, boosting's later FPR is 0.0176% and the weighted forest's is 0.0141%: both exceed that validation ceiling. SMOTE stays below it at 0.0088%. At the 0.5% setting, both forests catch more fraud with fewer false alarms than boosting; SMOTE has the best F1 of the three at that setting. The weighted forest reuses the same threshold at 0.5% and 1% because a looser validation limit does not improve its best attainable validation recall. These results demonstrate why a single score cannot establish a universal winner. They are descriptive, not a reason to retune on this observed later block.

## Measured prediction time

| Model | Single payment p50 | Single payment p95 | Batch of 128 p50 | Batch of 128 p95 | Fit time, excluding SMOTE resampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Histogram gradient boosting | 2.45 ms | 5.11 ms | 4.24 ms | 9.48 ms | 68.64 s |
| Class-weighted random forest | 44.12 ms | 66.41 ms | 56.21 ms | 79.60 ms | 55.21 s |
| SMOTE random forest | 45.95 ms | 68.34 ms | 57.21 ms | 79.24 ms | 298.91 s |

Batch times are for the whole batch, not per transaction. Windows 11, Intel Family 6 Model 154, 20 logical CPUs; scoring restricted to one computation thread and forest `n_jobs=1`. Three rounds, randomized model order, identical sampled inputs, warmups, 300 measured single-payment calls and 90 batch calls per candidate. Measurements include `predict_proba` handling of prebuilt numeric arrays, not feature construction, thresholding, loading, I/O, networking, or full API requests. Training used four forest workers; fitting times and scoring times therefore have different concurrency. These are local measurements for these particular configurations, not production latency guarantees or general speed claims about model families.

## Verification and interpretation

Six saved score vectors (validation and evaluation for three models) were independently recounted. Row identities match the chronological partitions exactly; confusion counts, rates, Wilson intervals, F1, AP, and ROC AUC reproduce the recorded JSON. Models, score files, configuration, source, dataset, split identities, and dependency versions are fingerprinted. The figure was rendered and visually inspected. All 93 project tests passed, including seven new checks covering timestamp boundaries, feature exclusion, training-only sampling, unchanged evaluation thresholds, checkpoint tampering, fit resumption, and one-time evaluation. The original frozen policy verified successfully; its completed final assessment was not rerun.

Keep gradient boosting as the **development baseline** selected by validation, and preserve both forests as alternatives for a future comparison across additional chronological windows. There are only 75 later-block frauds: for example, the primary recall Wilson 95% intervals are approximately 66.7–85.3% for boosting and 72.6–89.6% for the weighted forest. These marginal intervals assume independent rows and do not establish a statistically reliable paired difference. The outcome does not promote any candidate into the original service.

## Reproduce or inspect

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-experiments.txt
.\.venv\Scripts\python.exe -m scripts.run_common_benchmark fit
.\.venv\Scripts\python.exe -m scripts.run_common_benchmark evaluate
```

Use the existing Python 3.13 environment described in [reproducibility](reproducibility.md), with the optional experiment requirements above. The original CSV must be at `data/external/creditcard.csv`; its pinned SHA-256 is in [the configuration](../configs/common_benchmark.json). It is the same dataset acquired for the [notebook reproduction](notebook-reproduction.md), from the mirror linked by the TensorFlow tutorial, not the project's synthetic CSV.

The `fit` command trains the three fixed candidates and freezes validation thresholds. If fitting is interrupted, repeat that command: verified completed checkpoints are skipped. Once `freeze.json` exists, proceed to evaluation. The `evaluate` command scores the later block and measures warmed prediction calls. Evaluation is guarded against repeat runs. All data, models, row-level scores, and runtime reports remain ignored under `data/` and `reports/`. The original frozen synthetic policy is not changed. To repeat the experiment intentionally, pass `--output reports/common-benchmark-another-run` to both commands; retain the first run.

Reconcile the saved score vectors, model/checkpoint fingerprints, row identities, confusion counts, rates, AP, and ROC AUC before exporting reviewed aggregates:

```powershell
.\.venv\Scripts\python.exe -m scripts.report_common_benchmark
```

This is a development benchmark on public data already examined in earlier work. It has one seed and one chronological partition; it cannot establish production quality or performance on future datasets. Zero delay assumes training and validation labels are available immediately at their respective boundaries. Results are conditional on that assumption, not evidence that real fraud labels arrive instantly. Nothing here replaces the original frozen synthetic policy or reopens its completed final assessment.
