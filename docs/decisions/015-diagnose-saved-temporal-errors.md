# Decision 015: Diagnose errors before fitting more candidates

## Problem and choice

The [three-window comparison](../temporal-common-benchmark.md) favoured the class-weighted forest at the primary validation setting, but it still missed 44 frauds, raised 98 false alarms, and failed badly at one secondary threshold. Alternatives were adding more algorithms, combining existing alerts, changing the threshold, or diagnosing saved errors. Choose diagnosis first to identify a concrete next hypothesis and avoid repeatedly tuning against already observed evaluation outcomes.

## Method

Use existing, verified prediction files with their unchanged frozen thresholds. No model fitting or new predictions. Reconcile the source benchmark first, then group primary errors by fixed amount bands `[0,1)`, `[1,10)`, `[10,100)`, `[100,1000)`, and `>=1000`, four equal-duration segments within each evaluation period, and score positions relative to the frozen threshold. Amount bands are dataset units, not business-approved risk segments. Summaries include cohort denominators, not just error counts.

Count paired fraud detection disagreements and all eight three-model alert patterns. Recount the union of existing alerts descriptively to assess complementarity; it is not a newly validated ensemble. Inspect the secondary Window 1 threshold's exact ties and changes in genuine-score exceedance over time. Keep `>=` semantics; do not use this analysis to change thresholds or select a better comparator on observed evaluation rows.

Verify cohort totals and source fingerprints before and after diagnosis. Export aggregates and a figure to `docs/`; keep the 142 row-level missed-fraud/false-alarm cases only in ignored `reports/temporal-error-analysis/error_cases.csv`. Do not export original row indices or individual transaction records into Git.

## Evidence and next hypothesis

All three models miss the same 42 frauds. The weighted forest's 44 misses include 14 exact zero scores and 22 positive scores below half the threshold. Combining existing alerts would catch only two additional frauds with 79 additional false alarms in these observed rows. This does not support an immediate ensemble or a small blanket threshold reduction.

Fraud-count recall is 82.47%, but fraud-transaction-amount coverage is 67.10%. Seventeen missed transactions of at least 100 units account for 10,005.99 of the 10,279.41 missed fraud amount. This is transaction amount, not measured loss, recovery, or savings; low-value fraud is not thereby unimportant. Only four frauds have amounts of at least 1000, so that slice's 50% recall is highly uncertain.

At the secondary Window 1 threshold, genuine-score exceedance rises from 0.847% on validation to 4.020% on evaluation, and reaches 6.52–8.55% in later clock segments. Of 2,285 false alarms, 805 exactly equal the threshold; 1,480 are strictly above it. Boundary ties contribute, but cannot by themselves explain the failure. No causal explanation can be inferred from anonymous PCA features and time slices.

The next justified model experiment is a small **minimum-leaf-size comparison** of the weighted forest: retain the 300-tree, seed-42 baseline with leaf size 1, and test leaf sizes 5 and 20 with all other settings and windows fixed. Larger leaves average evidence from more training examples and may generalize better than pure narrow leaves; they can also increase false alarms or miss small fraud patterns. This is a hypothesis, not an implemented improvement. Continue validation-only threshold selection; any gains on this already explored data remain development evidence. Results, limits, commands, and checks are in the [error diagnosis report](../temporal-error-analysis.md). The original service and completed evaluations remain unchanged.
