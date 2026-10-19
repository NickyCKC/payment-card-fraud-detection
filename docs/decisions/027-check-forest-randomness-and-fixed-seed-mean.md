# Decision 027: Check randomness before selecting a small measured winner

The daily-phase forest's seed-42 result catches 208/251 frauds under 0.1% FPR in each period, one more than the older reference. Larger feature sets and several alternative learners failed to improve it. A small observed lead may depend on training randomness; measure this directly instead of selecting another unrelated default learner.

Copy the leading recipe exactly and change only random_state to two predeclared values, 7 and 19. Reuse the preserved seed 42 as comparator. Fit six new models across the same three chronological windows, with the same tree count, class weights, leaf size, inputs, and zero-delay assumption. Do not search or choose a seed after looking at later labels.

Also predeclare the equal arithmetic mean of scores in fixed member order 42, 7, 19. It is equivalent to averaging the votes of the three 300-tree forests when each has equal tree count. No new weights, calibration, or additional classifier fit are introduced. More trees may reduce sensitivity to a particular random draw but do not guarantee better capture or lower false positives. Using all three also has an inference/storage cost to measure before recommending it for serving.

Freeze every individual validation threshold and all three mean validation outcomes before generating any new later predictions. The mean freeze binds the individual all-model freeze and exact validation member hashes. Validate exact row/label alignment and all source identities. Preserve a one-time evaluation marker, reconstruct averaged scores from members, and independently check counts. Reject any policy that exceeds 0.1% FPR in a period, even if the pooled rate is lower. Individual seeds are stability diagnostics, not a post-evaluation seed search. A retrospective validation-only choice is labeled as such in aggregate output.

This is a development comparison on repeatedly observed two-day data, not an independent final assessment or a temporal guarantee. Source models and the original service remain preserved. The [stability report](../forest-seed-stability.md) records commands, results, and the resulting recommendation work.
