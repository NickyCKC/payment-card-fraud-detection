# Decision 019: Audit exact conflicts and earlier class neighbours

## Reasoning

Several tree configurations still miss many frauds at the confirmed 0.1% false-positive budget. Before endlessly adding similar trees, inspect whether the available anonymous inputs contain exact label contradictions and how the remaining frauds relate geometrically to earlier examples. This is descriptive diagnosis on explored data, not a new classifier result.

Group all 30 original inputs exactly and count groups containing both labels. Also group the 29 payment-pattern inputs after omitting absolute elapsed `Time`. Preserve simultaneous/time boundaries in all actual model experiments; this grouping does not alter splits. Do not include `Class` as a grouping feature. Exact duplicates can be identified without inferring business identities.

For each existing window, fit `StandardScaler` only on its training rows, omitting `Time` for this distance audit. For all evaluation frauds, find the nearest earlier genuine and fraudulent training example under Euclidean distance. Compare caught versus missed cohorts at the saved leaf-5 forest threshold. Use a fixed numerical tie tolerance of 1e-10. Retain row-level neighbour indices only in ignored local reports; publish aggregates and transform/source fingerprints.

## Evidence and limits

Neither 30-input nor 29-input grouping contains opposite-label exact matches. This rules out that particular observed contradiction; it does not prove separability or the possibility of full recall at low FPR. Among 207 caught frauds, 180 are closer to an earlier fraud than to an earlier genuine payment. Among 44 missed frauds, 42 are closer to an earlier genuine payment. No evaluation fraud is an exact repetition of a training pattern in this view.

Genuine training examples vastly outnumber frauds, so their closest neighbours are naturally favoured by sample density. One standardized Euclidean geometry is not a causal explanation, a Bayes-error bound, or a validated nearest-neighbour classifier. PCA components have no exposed business meaning. Use this evidence to test a different representation/learning bias, not to claim fraud is impossible to detect. Commands, cohort counts, checks, and limitations are in the [feature-pattern audit](../feature-pattern-audit.md).
