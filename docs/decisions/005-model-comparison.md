# Decision 005: Bounded tree comparison and measured prediction latency

## Problem

Historical features improve logistic regression, but a linear score cannot easily express interactions such as an amount being unusual for a particular spending history. Test whether tree models improve detection enough to justify their complexity and prediction cost.

## Alternatives

- Keep logistic regression without checking nonlinear models.
- Run a large hyperparameter search: increases cost and the chance of overfitting the same validation period.
- Compare a few fixed models with bounded complexity: makes the added value and trade-offs reviewable.

## Choice and reason

Use the third option. `configs/model_comparison.json` fixes six candidates before measurement: the amount rule, terminal-only and combined logistic references, a decision tree, random forest, and histogram gradient boosting. There are five fitted models per full run and no hyperparameter search. A second run repeats the identical configurations to check reproducibility, rather than trying new candidates.

The tree uses depth 6 and at least 50 training records per leaf. The forest uses 100 trees, depth at most 10, and at least 20 records per leaf. Boosting uses 100 iterations, at most 15 leaves per tree, learning rate 0.1, at least 30 records per leaf, and L2 regularization 1. These are bounded initial settings, not optimized values. Tree-family random seeds are 42. All trees use the 12 combined features. Logistic settings and all history windows stay unchanged.

Use training-only balanced class weights. Logistic scaling remains train-only; trees use raw numeric feature values. Disable boosting's automatic early stopping so it does not create an additional internal random validation split. The experiment uses the existing fixed chronological validation period for selection.

Keep the original 1% validation false-positive limit as the primary objective. Choose greatest recall, then fewer false positives, then earlier declared candidate order. Report AP and stricter operating points as supporting context. There is no agreed latency deadline or fraud/review cost model, so latency informs the recommendation without introducing a new selection target after seeing results.

## Timing method

Limit BLAS/OpenMP computation to one thread and forest jobs to one. Use identical sampled validation row positions for all candidates, fixed seed 42, and prebuilt float64 numeric arrays. Measure batch sizes 1 and 128, with three rounds and 20 warm-up calls per candidate/batch/round. Each candidate has 300 measured single-row calls and 90 measured 128-row calls. Randomize candidate order within each round. Report p50/p95 request durations measured with a high-resolution monotonic clock.

Logistic timing includes its fitted scaler. Amount scoring simply exposes the amount column. Exclude history updates, feature construction, threshold application, loading, serialization, API/network costs, and input-array construction. The machine is shared and CPU affinity/frequency are not fixed; report local measurements rather than a production service latency claim.

## Error inspection

For the selected model's frozen validation threshold, summarize outcomes by day, amount band, terminal-history size, and customer-history availability. These are descriptive groups, not additional model inputs or opportunities for more tuning. Inspect up to ten highest-score false alarms and ten lowest-score missed frauds locally. Avoid inferring a causal explanation from a feature value alone.

## Evidence and recommendation

See [comparison results](../model-comparison.md), the JSON summaries, and local artifacts. Gradient boosting catches 436 validation frauds and flags 276 genuine payments, leading the declared recall objective. The shallow tree catches 416 with 204 false positives and much lower measured prediction latency, making it a useful simpler alternative. Do not claim boosting dominates every operational preference.

All 43 tests pass. A second full run reproduces validation scores, metrics, and error summaries. Saved model reloads reproduce scores. Timing measurements vary, as expected. No final-test CSV is opened.

## Limitations

This is one synthetic chronological validation period, with model and threshold choices made using its outcomes. Shared transaction history, repeated development decisions, and the simple generator limit what these results establish. The settings are not a comprehensive comparison of model families. Model scores remain uncalibrated. Prediction timing alone cannot establish full-request performance. Daily and subgroup false-positive rates can exceed an aggregate target.

## Interview explanation

"I compared a small fixed set of models using the same time-safe features and false-positive limit. Boosting caught the most validation fraud, but a shallow tree offered fewer false alarms and cheaper prediction. I measured prediction latency separately from feature and API work, and inspected errors to understand where the chosen model still struggled."

## Implementation references

- [Histogram gradient boosting, including early stopping and class weights](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
- [Random forest parameters and parallel jobs](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html).
- [scikit-learn thread and resource controls](https://scikit-learn.org/stable/computing/parallelism.html).
