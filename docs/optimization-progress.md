# Card-fraud optimization progress

## Continuing objective

Find the best supported solution for the card-fraud problem, aiming for low false-positive rates and capture of every fraudulent transaction. This objective remains **active**. On October 19 the user explicitly confirmed **at most 0.1% of genuine payments flagged (one in 1,000)** as the final false-positive budget. Completion must address both fraud capture and this budget; flagging everything is not success. No current result establishes the joint target or guarantees future performance.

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

The [regularized boosting comparison](regularized-boosting.md) completed six further fixed fits and later evaluation, using unweighted and training-ratio-weighted XGBoost. All 18 comparison vectors and 153 operating points reconciled. XGBoost is isolated in an optional requirements file; core frozen dependencies are unchanged. All 118 local tests pass. The user has answered the operating-budget question: 0.1% maximum FPR.

## Current evidence and next action

| Primary development policy | Fraud caught / 251 | False alarms / 170,635 genuine | Actual FPR | Objective met? |
| --- | ---: | ---: | ---: | --- |
| Original weighted forest | 207 | 98 | 0.05743% | No: 44 misses |
| Weighted forest, leaf 5 | 207 | 94 | 0.05509% | No: 44 misses |
| Weighted forest, leaf 20 | 207 | 106 | 0.06212% | No: 44 misses |
| Conservative XGBoost, unweighted | 199 | 81 | 0.04747% | No: 52 misses |
| Conservative XGBoost, weighted | 201 | 115 | 0.06740% | No: 50 misses |

The weighted forest with leaf size 5 is the current highest-recall reference among these fixed candidates, with fewer false alarms than the other policies catching 207. This is not a global-best claim. Unweighted XGBoost can capture every observed fraud under validation-full-recall thresholds but flags 59.90% of genuine payments, so it fails the 0.1% budget. Weighted XGBoost also fails the joint objective.

The declared [higher-capacity XGBoost comparison](flexible-boosting.md) is complete: both weighting variants catch 195/251 frauds with 79 false alarms. Full-recall thresholds still need 58.43–74.61% FPR. Six new fits and 18 comparison vectors reconciled, but no improvement in capture was achieved. This rules out neither the whole family nor the possibility of further progress; it supports changing the next hypothesis.

## Current goal continuation

The preceding goal turn was **progress**, with committed leaf/boosting experiments and full-recall cost measurements. The current continuation also made progress: six higher-capacity fits, independent reconciliation, and an [exact/nearby feature-pattern audit](feature-pattern-audit.md). No opposite-label exact patterns were found, but 42 of 44 missed frauds lie closer to an earlier genuine example than an earlier fraud under a training-scaled Euclidean diagnostic. Unequal class sample sizes and metric choice prevent treating that as an impossibility proof.

The declared [scaled linear and neural payment-pattern classifiers](pattern-classifiers.md) completed six fits and later evaluation. They catch 176/251 and 170/251 frauds, versus the forest's 207, and both breach the 0.1% budget in Window 1. The neural model reaches its fixed 100-epoch budget with recorded convergence warnings, so this does not reject the whole model family. All 18 comparison vectors and 153 operating points reconciled.

The isolated [genuine-score budget calibration](genuine-score-calibration.md) replay is complete. Both alternatives catch 210/251 frauds, but with 289 and 227 false alarms (0.16937% and 0.13303% FPR), breaching the user's budget in two periods. The nominal statistical margin is not a temporal guarantee; neither policy is promoted. Source scores, the original service, and all prior operating points remain preserved. All 133 local tests pass.

## Next available action

The current goal continuation is **progress**: 12 additional classifier fits, a feature audit, independently checked outcome vectors, and two frozen threshold-policy replays changed the next hypothesis. It is not a verified wait or an impasse. No blocking condition has been established.

Next isolate **time representation in the weighted leaf-5 forest**. Keep 300 trees, the existing class weights, seed 42, all amount/PCA inputs, windows, zero delay, and validation operating-target rules unchanged. Predeclare two variants: omit absolute elapsed `Time`, or replace it with sine/cosine at a fixed 86,400-second period relative to dataset start. The periodic phase must not be called true local hour-of-day. This tests a feature representation directly in the strongest learner, unlike the earlier learner/amount/representation bundle. Neither variant has yet been fitted. Fit six models, freeze before new later predictions, independently reconcile and reject any period exceeding 0.1% FPR. Re-examine the full-recall gap; do not substitute higher FPR for the requested result.

The current highest-capture eligible primary reference remains the leaf-5 forest recipe evaluated through three refits: 207/251 frauds with 94 false alarms, pooled FPR 0.05509% and no window breach. It is not a single final deployment model or a global optimum. The requested full-capture plus 0.1% FPR objective remains unachieved and active; a 44-fraud shortfall and lack of independent longer-period validation explicitly contradict completion.
