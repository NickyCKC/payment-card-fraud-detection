# Class weighting across chronological windows

Completed six fixed-configuration fits per run, repeated twice. **The earlier recall advantage without weighting did not persist consistently.** Both methods caught almost the same number of frauds; weighting had higher average precision in all three development windows. These are synthetic development results, not a new final assessment.

## Experiment

Train each model at the start of its validation window on expanding history from January 1, 2026. Include only earlier transactions whose labels have arrived by fitting time. Preserve the seven-day delay, causal customer/terminal history, 12 features, seed 42, and the existing gradient-boosting settings. Within a pair, only balanced class weights versus no weights changes.

| Validation window, inclusive dates (2026) | Fit date | Eligible training payments | Training frauds | Validation payments | Validation frauds |
| --- | --- | ---: | ---: | ---: | ---: |
| January 24–30 | January 24 | 30,338 | 416 | 13,282 | 350 |
| January 31–February 6 | January 31 | 43,617 | 702 | 13,162 | 339 |
| February 7–14 | February 7 | 56,899 | 1,052 | 15,226 | 371 |

The validation windows do not overlap. Training sets expand and overlap; their outcomes are not independent replicates. Earlier confirmed outcomes can enter later fits once mature. A model remains fixed throughout its own window, while predefined historical features update causally as labels arrive.

## Primary results

Each model's threshold is selected within its own validation window to maximize recall under a 1% false-positive limit. All actual rates are below that limit. These results describe per-window achievable operating points, not the behavior of a threshold chosen before the window began.

| Window | Method | Fraud caught | Genuine flagged | Recall | Precision | Average precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| January 24–30 | No weighting | 219 / 350 | 128 / 12,932 | 62.57% | 63.11% | 0.6170 |
| January 24–30 | Balanced weights | 220 / 350 | 127 / 12,932 | 62.86% | 63.40% | 0.6499 |
| January 31–February 6 | No weighting | 220 / 339 | 125 / 12,823 | 64.90% | 63.77% | 0.6542 |
| January 31–February 6 | Balanced weights | 219 / 339 | 120 / 12,823 | 64.60% | 64.60% | 0.6651 |
| February 7–14 | No weighting | 216 / 371 | 143 / 14,855 | 58.22% | 60.17% | 0.5388 |
| February 7–14 | Balanced weights | 215 / 371 | 146 / 14,855 | 57.95% | 59.56% | 0.5615 |

![Recall and average precision over the three chronological development windows](temporal-weighting.png)

Across all three disjoint validation windows there are 1,060 frauds and 40,610 genuine payments:

| Descriptive combined result | No weighting | Balanced weights |
| --- | ---: | ---: |
| Fraud caught | 655 | 654 |
| Fraud missed | 405 | 406 |
| Genuine payments flagged | 396 | 393 |
| Recall from summed counts | 61.79% | 61.70% |
| Precision from summed counts | 62.32% | 62.46% |
| False-positive rate from summed counts | 0.9751% | 0.9677% |

The combined counts describe three different fitted models and separately selected thresholds per method; they do not describe a single deployable policy. Precision and recall are recomputed from counts, not averaged across windows. Raw scores are not pooled to compute cross-model AP. Per-window F1, ROC-AUC, thresholds, full confusion counts, review fractions, and secondary 0.1%/0.5% operating points are in [the JSON evidence](temporal-weighting-results.json).

## What this means

Unweighted models win recall in two windows, but each difference is exactly one fraud. Balanced weights win recall in the first window and have higher average precision in all three. The first experiment's six-fraud advantage without weighting on a full 15-day period therefore does not establish a consistent benefit across these refitted, shorter windows. The protocols differ, so this is not an exact decomposition of that earlier full-period result.

Both methods have lower recall and average precision in the third window. Because both training history and validation period change, this experiment cannot isolate the cause or prove concept drift. Shared synthetic customers/terminals, expanding training, and only three windows limit generalization. No significance or real-payment claim follows.

**Keep the frozen weighted policy unchanged.** This comparison provides no consistent substantial recall advantage warranting replacement, while weighting maintains better ranking quality across the observed windows. That is a decision about the present evidence, not proof that weighting is universally preferable.

## Verification and reproduction

Two complete runs produced identical score vectors, row-level validation CSV bytes, operating points, and summaries. The five new tests check: window boundaries/overlap/delay declarations; a label arriving exactly at fitting versus one second late; identical eligible training and model parameters within each pair; rejection of future timeline rows; and count-based aggregation. All 77 local unit/integration tests pass. The frozen policy verified before and after, and the completed final evaluator was not invoked. Hosted CI was not run.

From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-experiments.txt
.\.venv\Scripts\python.exe -m scripts.compare_temporal_weighting
.\.venv\Scripts\python.exe -m scripts.compare_temporal_weighting --output reports/temporal-weighting-repeat
.\.venv\Scripts\python.exe -m scripts.check_project
```

Existing development splits and original frozen artifacts are required. The runner prints six window/method metric summaries, verifies the frozen policy, and saves results under ignored `reports/temporal-weighting/`. Fit times are local descriptive measurements at one computation thread, excluding feature replay/scoring/plotting; they are not a latency benchmark. Reviewed results and the chart are stored in `docs/`. See [decision 010](decisions/010-temporal-weighting-comparison.md) for the design and limitations.

Label-delay sensitivity remains a separate next experiment. A revised model still requires a new honest final-evaluation protocol; the original final period is already observed.
