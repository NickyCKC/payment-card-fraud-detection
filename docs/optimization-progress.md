# Card-fraud optimization progress

## Continuing objective

Maximize validated fraud recall while flagging **at most 0.1% of genuine payments (one in 1,000)**. The user clarified that 100% recall is the aspiration, not a required pass condition. Apply the ceiling in every observed period; pooled results alone do not establish eligibility. The comparative search now has a retained recommendation under this clarified criterion; the completion evidence is recorded below. No current experiment guarantees future performance or establishes a global optimum.

Earlier entries below record the search when full capture was treated as a joint pass condition. That historical interpretation has been superseded by the clarification above; the actual measured counts and rejected FPR breaches remain valid.

## Evidence carried forward

The previous error-analysis milestone was **progress**: committed source, aggregate evidence, an inspected chart, 108 passing tests, and findings that changed the next action. The [three-window comparison](temporal-common-benchmark.md) established the weighted forest as the strongest primary development candidate among the compared configurations: 207/251 frauds caught and 98 false alarms, leaving 44 misses. The [error diagnosis](temporal-error-analysis.md) found strong shared misses and a secondary threshold instability. Earlier evaluations and the original frozen v1 final assessment remain unchanged.

## Current work

- [x] Inspect the actual worktree and active objective before continuing.
- [x] Fix a small leaf-size intervention and validation recall targets, including full recall.
- [x] Complete six new fits and freeze validation decisions.
- [x] Reconcile later predictions, compare to the preserved reference, and quantify the full-recall FPR gap.
- [x] Use that evidence to choose the next model or representation experiment: regularized boosting.
- [x] Select and independently reconcile the strongest measured policy under the clarified recall/FPR criterion; preserve all assessment limits in the final recommendation.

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

## Time-feature comparison completed

The [time-feature comparison](forest-time-views.md) completed six fixed fits, frozen validation thresholds, and one-time later evaluation. All 18 comparison vectors and 153 operating points reconciled. All 137 local tests pass. Omitting time catches 207/251 frauds with 89 false alarms (0.05216% FPR). A fixed 24-hour relative phase catches 208/251 with 101 false alarms (0.05919% FPR). Both remain below 0.1% in every period. This is a small development gain, not independent confirmation of an improvement. Full-validation-recall thresholds flag every genuine later payment.

The highest-capture eligible primary recipe observed so far is now the cyclic-time leaf-5 forest: 208 caught, 43 missed, and no window FPR breach. The original elapsed-time reference remains preserved; the no-time variant has the highest pooled F1 in this particular comparison. These are three-refit recipes, not final deployment models or global optima. No service model is promoted.

## Ranking-headroom diagnosis completed

The [ranking-headroom diagnostic](ranking-headroom.md) audited all 13 original-data chronological scoring recipes and 39 evaluation vectors. It independently reconciled the best hindsight recall under 0.1% FPR per period against ROC enumeration and confusion matrices. The strongest frozen eligible recipe still catches 208/251 frauds with 101 false alarms. Its hindsight ceiling catches 210; the highest ceiling across existing recipes is 211 (no-time forest). These label-informed thresholds are not eligible policies. This evidence supports changing ranking rather than repeatedly tuning thresholds. All 141 local tests pass; no additional fit, prediction, or original-final evaluation was performed.

## Fixed score combinations completed

The [forest-XGBoost combination replay](score-combination.md) froze all six validation thresholds and three rule selections before later combinations. The mean catches 200/251 frauds with 84 false alarms; the maximum catches 201 with 115. Both remain below 0.1% FPR in every period, but the forest alone catches 208 with 101. Validation selected the mean in all three periods, so the validation-selected recipe also catches 200. Neither combination improves the user's objective and neither is promoted. All 12 source vectors, six saved combined evaluation vectors, and 12 operating points independently reconcile. All 145 local tests pass. No new classifier fit, base-model prediction, or original-final evaluation was performed.

## RBF kernel comparison completed

The [kernel landmark comparison](kernel-classifiers.md) completed six fixed fits and frozen-threshold later evaluation. Ordinary random landmarks catch 61/251 frauds with 64 false alarms, but breach the budget in Period 1 and produce no alerts in the next two periods. Class-balanced landmarks catch 100 with 186 false alarms, breaching in Periods 1 and 3. Random selection contains no fraud reference rows in the first two training windows; class-aware training-only selection fixes coverage but not the required performance. Both are rejected. All 18 comparison vectors and 153 operating points independently reconcile, and all 150 local tests pass. The model, width, approximation, and regularization limits remain explicit.

## Forest split feature coverage completed

The [feature-coverage comparison](forest-feature-coverage.md) completed six fixed fits and frozen-threshold later evaluation. Half-feature splits catch 201/251 frauds with 134 false alarms, breaching Period 1 FPR. All-feature splits catch 179 with 117 false alarms and no breach. Neither improves on the square-root daily-phase forest's 208 caught and 101 false alarms. Source data, thresholds, and the original service remain preserved. All 18 comparison vectors and 153 operating points independently reconcile; the chart was inspected. All 152 local tests pass.

## Fixed seed stability completed

The [seed stability comparison](forest-seed-stability.md) completed six additional fits at predeclared seeds 7 and 19, then froze individual and equal-weight-mean validation thresholds before later predictions. The original seed 42, both new seeds, and their fixed mean all catch exactly the same 208/251 frauds and miss the same 43. False alarms are 101, 132, 123, and 118 respectively; every period remains below 0.1%. The mean adds 17 false alarms without more capture, so it is rejected as a replacement. The original reference remains the recommended measured recipe.

All 18 member/reference vectors, six reconstructed/persisted mean vectors, and 204 operating points independently reconcile. A separate read-only overlap audit confirms identical caught fraud cases and reports genuine-alert variation. Its union/intersection values are diagnostics, not eligible newly selected policies. All 158 local tests pass. Model binaries, row-level outputs, source identities, and the original service remain preserved.

## Recommendation and retained candidate completed

The [consolidated recommendation](solution-recommendation.md) ranks 24 primary policies on the same chronological original-card periods using the user's clarified maximum-recall/0.1% criterion. Sixteen remain within the ceiling in every period; eight fail. Source/checkpoint/model hashes and all 144 primary validation/evaluation operating points reconcile. The original seed-42 daily-phase forest wins: 208/251 frauds, 101/170,635 false alarms, no period breach. The three predetermined seeds and fixed mean catch exactly the same fraud cases, while the original has fewer false alarms.

The unchanged third-window model and its validation threshold 0.24133462643326994 are retained separately as original-card-candidate-v1. It reproduces all 56,962 previously recorded scores and review flags bit for bit. Its own observed period result is 61/75 frauds and 33/56,887 false alarms; it must not inherit the three-refit pooled result as single-model performance. No training on evaluation rows or new final assessment was performed.

A strict local scorer, frozen input/version/checksum manifest, ignored model bundle, and artificial example are implemented. A checked temporary restoration and fresh Python process import the scorer and transformer from the bundle and reproduce the same example output. Local single-row pipeline and validated-call timings are recorded with exclusions; they are not HTTP or full-request latency. The original synthetic service and frozen assessment remain verified. All 165 local tests pass.

## Completion audit for the clarified project objective

| Requirement | Current evidence |
| --- | --- |
| Maximize measured fraud capture under the genuine-payment false-positive ceiling | 24-policy score reconciliation selects the highest capture among eligible cases, then fewer false alarms |
| At most 0.1% FPR in each observed period | Selected policy records 48/56,842, 20/56,906, and 33/56,887 false alarms; all pass |
| Treat full recall as aspirational without hiding misses | 208/251 caught and 43 missed are explicit; higher-capture budget violators are rejected |
| Use validation thresholds and preserve honest assessment scope | All thresholds remain frozen; selection and consistency replay are labeled development evidence on explored data |
| Provide a concrete reproducible selected solution | Separate exact model, threshold, input contract, scorer, bundle, checksum/version checks, CLI smoke, and fresh-process restoration pass |
| Preserve original service, source/data boundaries, and privacy | Policy v1 verifies, final evaluator is not invoked, and raw data/models/row scores/logs remain outside Git |
| Verify implementation and reporting | 165 tests, independent confusion-matrix checks, source/model hashes, exact score/flag replay, and checked documentation links |

This completes the current comparative search and retained project recommendation under the user's clarified criterion. It does not establish a global optimum, guarantee future FPR, capture every fraud, provide independent longer-period confirmation, or deploy real-payment processing. Those would require additional suitable data and separately stated operational requirements. No further work is claimed complete merely from the current tests or model scores.
