# Class imbalance comparison

The experiment is complete: eight fixed-configuration fits per run, repeated twice with identical scores and detection metrics. Results are exploratory synthetic validation measurements, not new final-test results. Policy v1 remains unchanged.

## What was held fixed

- Training: 43,617 eligible payments, including 702 frauds and 42,915 genuine transactions.
- Validation: 28,388 payments, including 710 frauds and 27,678 genuine transactions; no validation resampling.
- Existing chronological protocol, seven-day delayed labels, timestamp-grouped replay, and the same 12 features.
- Existing histogram gradient-boosting parameters and model seed 42. Only class weighting or training resampling changes.
- Threshold chosen separately for each model using the existing recall objective under a 1% validation false-positive limit. Thresholds are selected and measured on this same period, so these are development comparisons.

Both resampling methods target a 1:1 training ratio. Undersampling fits 1,404 original examples; SMOTE fits 85,830 examples, including 42,213 interpolated minority points. Neither method changes the real validation fraud frequency. Sampling seeds 42, 43, and 44 test variability; they do not constitute three independent datasets.

## Results at the 1% false-positive limit

| Method | Sampling seed | Fraud caught / 710 | Genuine flagged / 27,678 | Recall | Precision | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No weighting | — | 442 | 276 | 62.25% | 61.56% | 0.6190 | 0.5958 |
| Balanced class weights | — | 436 | 276 | 61.41% | 61.24% | 0.6132 | 0.6123 |
| Random undersampling | 42 | 443 | 264 | 62.39% | 62.66% | 0.6253 | 0.6072 |
| Random undersampling | 43 | 399 | 256 | 56.20% | 60.92% | 0.5846 | 0.5868 |
| Random undersampling | 44 | 419 | 272 | 59.01% | 60.64% | 0.5981 | 0.5769 |
| Ordinary SMOTE, exploratory | 42 | 445 | 274 | 62.68% | 61.89% | 0.6228 | 0.6227 |
| Ordinary SMOTE, exploratory | 43 | 445 | 270 | 62.68% | 62.24% | 0.6246 | 0.6216 |
| Ordinary SMOTE, exploratory | 44 | 443 | 269 | 62.39% | 62.22% | 0.6231 | 0.6230 |

All actual validation false-positive rates are below 1%; their exact rates, thresholds, missed fraud counts, review fractions, secondary operating points, ROC-AUC, and measured fitting times appear in [the JSON report](imbalance-results.json). F1 is the fraud-class harmonic mean of precision and recall at the selected threshold, not weighted/macro F1 or an independently optimized threshold.

![Precision-recall curves for the unchanged-data baselines and sampling seed 42](imbalance-precision-recall.png)

The chart uses predeclared seed 42 for readability, not the best observed seed. All eight full curves are saved locally in `reports/imbalance/precision-recall.json`. Average precision summarizes ranking across thresholds and is not the precision at the selected operating point. ROC-AUC is secondary; no method is chosen using overall accuracy.

## Interpretation

**Class weighting did not win every metric.** Unweighted learning caught six more frauds at the same 276 false alarms, while balanced weights had higher overall average precision. This illustrates why ranking quality and performance at a particular review threshold can disagree. Neither observation establishes which is better on future payments.

**Undersampling was sensitive to the retained genuine examples.** Recall ranged from 56.20% to 62.39%. It discards 42,213 genuine training examples and can lose useful information. Seed 42 alone would hide the weaker other results. This is observed seed variation, not a statistical significance test.

**Ordinary SMOTE improved these validation metrics modestly, but generated invalid feature combinations.** It caught 7–9 more frauds than balanced weighting, with 2–7 fewer false alarms. All 42,213 added rows in each seed violated at least one audited constraint. For seed 42, 41,882 had fractional transaction counts, 2,006 had nonbinary flags, and 42,209 violated the existing relationship between amount, customer mean, and amount ratio. Almost all interpolated time sine/cosine pairs also left the unit circle. The original development features passed all the same checks at tolerance 1e-8. No examples were rounded or repaired.

These violations do not prove that feature-space augmentation is never useful. They mean this experiment cannot claim to create realistic additional payments. Preserving binary flags alone would not solve all the dependent-feature constraints. The SMOTE candidate remains exploratory and is not used by the service.

## Timing and reproducibility

The report records sampling/preparation time separately from classifier fitting, on the local Windows machine with one computation thread. Import time is excluded; feature replay, validation scoring, plotting, API calls, and network are outside both timers. Candidate order is fixed and there is no repeated timing benchmark, so these durations are descriptive only and do not establish a general speed ranking.

The second complete run reproduced all validation score vectors, row-level score CSV bytes, confusion metrics, sampler metadata, and precision-recall curve values exactly. Weighted-model metrics also exactly matched the original reviewed Stage 5 baseline. Frozen policy verification passed before and after both runs. The new loader is tested with only training, pending-history, and validation files present; no final or label-wait CSV is needed. The completed final evaluator was not invoked.

All 72 local unit/integration tests passed after the extension, including five new checks covering sampler preservation/repeatability, training-only scaling, invalid synthetic features, development-only loading and hash checks, and F1 at the selected operating point. Dependency validation also passed.

## Reproduce

From the repository root in Windows PowerShell, with the existing frozen artifacts and development splits present:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-experiments.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.compare_imbalance
.\.venv\Scripts\python.exe -m scripts.check_project
```

Use `--output reports/imbalance-repeat` for a separate second run. The optional experiment dependency file adds pinned imbalanced-learn and charting packages; the frozen requirements file is unchanged. The manual CI workflow installs the optional packages so sampler tests run; no hosted CI run is claimed. Without these optional dependencies, the two sampler-specific unit tests explicitly skip.

The command prints eight AP/TP/FP/F1 summaries and completes after verifying the weighted reference and frozen policy. Generated score rows, full curves, and reports stay ignored under `reports/imbalance/`; reviewed results and this chart are in `docs/`. See [decision 009](decisions/009-imbalance-comparison.md) for experimental choices and sources.

## Next step

Check whether the unweighted/weighted trade-off persists across chronological development windows. Delay sensitivity is a separate subsequent experiment. Any revised policy needs an honestly reserved new evaluation period; the already observed v1 final period cannot be reused as an untouched final test. No promotion or real-payment performance claim follows from this comparison.
