# Card-fraud optimization progress

## Continuing objective

Find the best supported solution for the card-fraud problem, aiming for low false-positive rates and capture of every fraudulent transaction. This objective remains **active**. The 0.1% validation FPR ceiling is an existing experimental comparison setting, not a user-approved business requirement or a substitute for the broader objective. No current result establishes 100% fraud capture at low FPR or guarantees future performance.

## Evidence carried forward

The previous error-analysis milestone was **progress**: committed source, aggregate evidence, an inspected chart, 108 passing tests, and findings that changed the next action. The [three-window comparison](temporal-common-benchmark.md) established the weighted forest as the strongest primary development candidate among the compared configurations: 207/251 frauds caught and 98 false alarms, leaving 44 misses. The [error diagnosis](temporal-error-analysis.md) found strong shared misses and a secondary threshold instability. Earlier evaluations and the original frozen v1 final assessment remain unchanged.

## Current work

- [x] Inspect the actual worktree and active objective before continuing.
- [x] Fix a small leaf-size intervention and validation recall targets, including full recall.
- [x] Complete six new fits and freeze validation decisions.
- [x] Reconcile later predictions, compare to the preserved reference, and quantify the full-recall FPR gap.
- [x] Use that evidence to choose the next model or representation experiment: regularized boosting.
- [ ] Find and independently verify a solution that meets the full objective; do not claim this is complete based only on partial development gains.

See the [leaf experiment](forest-leaf-experiment.md) for its protocol, commands, and resulting evidence. Data here is the already explored original anonymized card dataset with zero simulated label delay. A separate longer-period dataset is still needed to support broader generalization claims.

## October 19 leaf experiment evidence

The current goal turn made progress: six new fits, all-model freezes, later evaluation, independent score reconciliation, and full-recall cost measurements. Leaf 5 catches 207/251 frauds with 94 false alarms, a small reduction from the reference's 98, but still 44 misses. All validation-frozen 100%-recall thresholds flag every genuine evaluation payment. Even favourable hindsight thresholds for leaf 20 need 44.70–64.36% FPR. This contradicts completion of the requested joint objective. The next experiment is a small, documented regularized boosting comparison; the goal stays active.

The [regularized boosting comparison](regularized-boosting.md) now has six completed fixed fits and frozen thresholds, using unweighted and training-ratio-weighted XGBoost. Later evaluation and reconciliation are next. XGBoost is isolated in an optional requirements file; core frozen dependencies are unchanged. All 118 local tests pass. An optional user question is pending to clarify the final false-positive budget; existing experiments continue to use the established 0.1% comparison ceiling while that preference is unresolved.
