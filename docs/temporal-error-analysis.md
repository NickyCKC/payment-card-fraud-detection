# What the weighted forest misses and flags

Completed October 18, 2026 using **saved predictions only**, with no model retraining, new predictions, threshold changes, or delayed-label simulation. The [three-window benchmark](temporal-common-benchmark.md) is preserved. The purpose is to identify a concrete next experiment, not report a newly improved model. See [Decision 015](decisions/015-diagnose-saved-temporal-errors.md) and the [reviewed aggregate JSON](temporal-error-analysis-results.json).

## Main findings

The weighted forest's primary results remain **207/251 frauds caught, 44 missed, and 98 false alarms** across 170,886 distinct evaluation transactions. All three candidates miss the same 42 frauds. Most misses are far below the weighted forest's decision threshold. Combining current alerts adds little fraud coverage and considerably more false alarms. The remaining errors therefore point toward improving what the model learns rather than merely adding the other existing alerts.

![Amount slices, score positions, model overlap, and the secondary threshold failure](temporal-error-analysis.png)

## Are the models making different mistakes?

Each pair compares the exact same 251 fraudulent transactions, using each model's own validation-frozen primary threshold.

| Comparison | Both catch | Weighted forest only | Other model only | Both miss |
| --- | ---: | ---: | ---: | ---: |
| Weighted forest vs boosting | 202 | 5 | 1 | 43 |
| Weighted forest vs SMOTE forest | 201 | 6 | 1 | 43 |

All three simultaneously miss **42**. Boosting catches one fraud missed by the weighted forest, and SMOTE catches a different one. If we simply combined every existing alert, the descriptive recount would catch 209 frauds with 177 false alarms, compared with 207 and 98 for the weighted forest alone: **two additional frauds with 79 additional false alarms**. This union was not fitted, threshold-selected, or tested as a new deployment policy; the saved alert pattern counts describe the observed trade-off only. It provides little support for making that the immediate next implementation.

## Are the misses near the decision boundary?

| Weighted forest score, relative to its own frozen window threshold | Missed fraud | Genuine transactions in the same band |
| --- | ---: | ---: |
| Exactly zero | 14 | 131,452 |
| Positive, below half the threshold | 22 | 38,859 |
| From half the threshold to just below it | 8 | 226 |

Thus **36/44 misses lie below half the threshold**, including 14 zero scores. A small threshold reduction cannot recover most of them. The zero-score frauds share the same score as 131,452 genuine transactions; a nonpositive threshold would flag all of those as well under the existing `>=` policy. A zero forest score is a model output, not proof that fraud is impossible. Scores from class-weighted trees are not assumed to be calibrated fraud probabilities.

The bands use each window's own threshold; they do not pool raw scores as if three separately fitted models had identical scales. Every error remains classified under its original frozen threshold.

## Transaction amounts expose a different weakness

| Amount band, dataset units | Fraud transactions | Fraud caught | Missed fraud | Recall | Genuine payments | False alarms | Genuine-payment FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `[0,1)` | 45 | 39 | 6 | 86.67% | 10,532 | 31 | 0.2943% |
| `[1,10)` | 81 | 68 | 13 | 83.95% | 50,453 | 29 | 0.0575% |
| `[10,100)` | 54 | 46 | 8 | 85.19% | 76,992 | 21 | 0.0273% |
| `[100,1000)` | 67 | 52 | 15 | 77.61% | 30,945 | 16 | 0.0517% |
| `>=1000` | 4 | 2 | 2 | 50.00% | 1,713 | 1 | 0.0584% |

Amounts exactly at a boundary enter the next band, so all transactions belong to one and only one slice. The global 0.1% validation ceiling is not a per-amount-group guarantee: the under-1 slice's evaluation FPR is 0.2943%, despite the pooled primary FPR being 0.0574%.

The model catches **82.47% of fraudulent transactions but 67.10% of their total transaction amount**: 20,961.69 out of 31,241.10 units. The missed total is 10,279.41. Seventeen missed frauds with amounts of at least 100 account for 10,005.99 of that missed total. These are summed transaction amounts, not actual losses, prevented losses, recoveries, or financial savings. Neither a business loss function nor alert handling costs are known. The four-case `>=1000` slice is too small for a robust large-transaction performance claim, and small transactions may still be important.

## Why did the secondary 1% setting fail?

For Window 1, keep the exact original secondary threshold **0.013333333333333334** and `score >= threshold`.

| Period | Genuine transactions | False alarms | Actual FPR | Genuine scores exactly at threshold | Genuine scores strictly above |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 28,445 | 241 | 0.8472% | 80 | 161 |
| Evaluation | 56,842 | 2,285 | 4.0199% | 805 | 1,480 |

Exact-boundary ties account for 805 evaluation false alarms, but another 1,480 are strictly above the threshold. The latter alone represent about 2.60% of genuine payments, so this is not just an equality or rounding issue. The saved policy uses full-precision thresholds throughout; it was not changed to `>`.

Four equal-clock-duration segments within the evaluation period show where the rate rose. They are not four equally sized transaction samples:

| Segment, in chronological order | Genuine transactions | False alarms | Actual FPR |
| --- | ---: | ---: | ---: |
| 1 | 29,011 | 362 | 1.2478% |
| 2 | 9,059 | 591 | 6.5239% |
| 3 | 4,561 | 390 | 8.5508% |
| 4 | 14,211 | 942 | 6.6287% |

The same fixed threshold flags a much larger share of genuine payments later in time. This is evidence of a changed distribution of genuine model scores. It does not identify its cause or prove that one particular feature caused drift. The anonymized PCA features do not reveal merchants, devices, payment channels, customers, or the business reason for an individual error. Primary-setting time slices for every window are retained in the JSON; even a whole-window FPR below its ceiling can hide shorter intervals above it.

## Next experiment justified by this diagnosis

Keep the weighted forest as the main development candidate and test **minimum leaf sizes 1, 5, and 20**, leaving 300 trees, seed, class weighting, original inputs, chronological windows, and validation threshold selection unchanged. A leaf is the training subset a decision tree ends at; requiring more examples per leaf reduces reliance on narrow pure subsets and may improve generalization. It could also smooth away useful fraud patterns or increase false alarms. The 14 zero-score misses and weak complementarity make this a more focused hypothesis than adding an ensemble immediately.

That experiment is **proposed, not run in this step**. The data has already informed development choices, so further gains here cannot be presented as fresh final-test improvements. A separate, longer-period dataset would be needed to assess broader generalization. No production policy, cost objective, or new threshold has been inferred from these error slices.

## Reproduce and inspect

From the repository root in PowerShell, using the existing optional experiment dependencies:

```powershell
.\.venv\Scripts\python.exe -m scripts.analyze_temporal_errors
```

The command first verifies the upstream 18 saved score vectors, 72 operating points, exact row identities, and model/checkpoint fingerprints. It then writes deterministic aggregate JSON and a figure to `docs/`, and local artifacts under `reports/temporal-error-analysis/`. `--source` selects an existing temporal benchmark runtime directory; `--output` selects a separate diagnostic runtime directory. An output equal to the source benchmark directory is rejected.

For detailed local review, open **`reports/temporal-error-analysis/error_cases.csv`**. It contains 142 rows: 44 missed frauds and 98 false alarms, with source row index, time, amount, label, score, frozen threshold, and the other models' alert decisions. This file is ignored and is not committed; only reviewed aggregates and the chart enter Git. Source benchmark metadata fingerprints are checked before and after diagnosis, and per-window and pooled cohort counts reconcile to the original confusion totals.

Eight new tests check exact thresholds, amount boundaries, clock-duration slices, cohort accounting and empty groups, paired disagreements, relative score bands, output-directory protection, and a toy integration that forbids fitting or prediction. The original frozen model, completed final assessment, and previous benchmark reports remain unchanged.

All **108 repository tests passed**. The full check verified the original frozen policy and did not invoke the final evaluator. The generated figure was visually inspected, and Git's ignore rule was explicitly checked for the local case CSV.
