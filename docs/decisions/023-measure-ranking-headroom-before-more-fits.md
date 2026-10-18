# Decision 023: Separate threshold-transfer loss from ranking limitations

The user clarified the objective: maximize validated recall under at most 0.1% genuine-payment false positives; 100% recall is an aspiration rather than a required pass condition. Keep the ceiling binding in each observed period. A pooled rate can conceal an unacceptable period.

The cyclic-time forest catches 208/251 frauds within the ceiling. Before fitting more models, inspect how many each existing ranker could catch if the later labels were known. This is deliberately a hindsight diagnostic, not a validation-selected policy or a new test result. Use the same three chronological periods, all saved original-data candidates, and zero simulated label delay.

Enumerate complete tied-score groups from highest to lowest. Among groups whose empirical FPR is at most 0.1%, maximize caught fraud, then minimize false alarms. Never split ties by label or row order. Compare those counts with the already frozen validation threshold. Independently verify the enumeration against the existing ROC threshold search and a confusion matrix, after auditing source model/checkpoint/score identities. Save only aggregate results in Git.

A small gap means threshold tuning alone cannot greatly improve that fixed scoring model on these rows. A large gap suggests threshold transfer is costly, but does not identify a deployable future threshold. Neither diagnostic establishes an upper bound for all models or guarantees future performance. Any new policy must still choose thresholds from validation data alone.

See the [ranking-headroom report](../ranking-headroom.md) for results and the next decision. The original frozen service and consumed assessments remain unchanged.
