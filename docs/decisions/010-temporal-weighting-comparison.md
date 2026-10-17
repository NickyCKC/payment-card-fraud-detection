# Decision 010: Compare class weighting across chronological development windows

## Problem

The first imbalance experiment found higher recall without weighting at its chosen operating point, but higher average precision with weighting. A single period cannot establish a consistent preference.

## Choice

Declare three non-overlapping validation windows before measurement: January 24–30, January 31–February 6, and February 7–14, 2026. Fit weighted and unweighted histogram gradient boosting at the start of each window, using expanding history from January 1. A training transaction must occur before fitting and its label must be available at or before that instant. Retain the seven-day label-delay assumption, the same 12 feature definitions, model seed 42, and all existing model hyperparameters. Only `class_weight` differs within each pair. Six fits per complete run; no parameter search or resampling.

Alternative: use random folds. Rejected because they mix earlier and later transactions and do not represent the question about performance over time. Alternative: add later synthetic days immediately. Deferred because this stage checks existing development behavior and preserves the final assessment boundary.

## Threshold interpretation

Use the same existing threshold selection rule separately in each window: highest recall under each false-positive limit, then fewer false positives, then higher threshold. Report 1% as primary and 0.1%/0.5% as secondary, alongside average precision and ROC-AUC from continuous scores, fraud F1, confusion counts, and review fraction.

This is exploratory validation, not a deployment simulation. A threshold selected using a window's labels is not available at the start of that window. It describes the model's attainable operating point on that window; it does not prove that an earlier-selected fixed threshold maintains the target on later payments. The prior completed final assessment remains evidence of that limitation.

## Information boundaries

Read only the existing training, pending-before-fit, and validation CSVs, checking their manifest hashes and original protocol. No raw full-data file, label-wait CSV, or final-test CSV is opened. Replay the development timeline once with the existing causal timestamp-grouped history engine; earlier feature rows cannot use future labels. Early windows may validate rows belonging to the original development training/pending partitions, but their new fitted models use only earlier mature labels.

Training sets overlap and expand. Later fits can learn labels from earlier windows once mature; they never update within their own validation window. Predefined historical features can still update as earlier labels arrive. Validation windows are disjoint, so their confusion counts may be summed descriptively; they are not independent statistical replicates. Do not pool raw scores/AP across different fitted models or claim a significance result from three windows.

## Evidence and outcome

See [the reviewed comparison](../temporal-weighting.md) and [JSON evidence](../temporal-weighting-results.json). Without weighting, the three windows catch 655 frauds and flag 396 genuine payments. Balanced weights catch 654 and flag 393. Balanced weights produce higher average precision in every window. The recall difference in each window is exactly one fraud, changing direction across windows. There is no consistent material recall advantage supporting a switch from the frozen policy.

Two complete runs reproduce all score vectors, validation CSV bytes, confusion metrics, and summaries exactly. Five new checks cover window bounds, label-maturity boundaries, paired training equivalence, development-only limits, and aggregation. Frozen policy verification passes before and after; no promotion or new final assessment occurs.
