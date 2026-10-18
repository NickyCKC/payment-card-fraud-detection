# Decision 024: Test two fixed forest–boosting score combinations

The [ranking-headroom audit](../ranking-headroom.md) found at most 211/251 frauds detectable under 0.1% FPR by any existing fixed ranker, even with hindsight thresholds. The strongest frozen eligible policy catches 208. More threshold tuning has limited room on these scores; test whether different learners provide complementary ordering instead.

Combine the saved daily-relative-phase forest and conservative class-weighted XGBoost. Predeclare two rules: an equal arithmetic mean and elementwise maximum. Do not search weights, tune after later outcomes, fit preprocessing on validation, or reinterpret the raw scores as calibrated fraud probabilities. The maximum could amplify genuine outliers; the mean could dilute a correct single-model alert. Both are hypotheses to measure.

Use the same three expanding chronological windows and original card data with zero simulated delay. Audit source models and align saved scores by exact row indices and labels. Derive six thresholds solely from validation labels under the existing inclusive >= rule and 0.1% FPR ceiling. Also freeze a per-period rule selection by greatest validation recall, then fewest false alarms, then mean before maximum. Freeze every threshold and selection before computing any later combinations. Existing base-model evaluation scores have already been observed; this remains development replay, not a fresh test.

Evaluate once, keep a start marker, save ignored combined score vectors, and independently reconstruct every validation choice and evaluation count before exporting aggregates. Compare both fixed rules, the validation-selected recipe, and the preserved forest. Reject a policy if any period exceeds 0.1%, even when pooled FPR is lower. No new classifier fit or base-model prediction is needed. Do not promote to the original frozen service automatically.

Results and commands belong in the [combination report](../score-combination.md). The goal is maximum supported recall within the user's binding false-alarm budget; full capture is aspirational.
