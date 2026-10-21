# Joint capture and false-alarm improvement

The active objective is to explore experiments that increase fraud caught and reduce false alarms. The unchanged comparison reference catches 208/251 frauds and flags 101/170,635 genuine payments. Strict joint improvement means more capture and fewer false alarms on identical rows, with at most 0.1% FPR in every chronological period. Partial tradeoffs are reported separately. Data remains previously explored development data with zero simulated label delay; no fresh-final or production claim is intended.

## Current experiments

1. [Moment-only forest additions](forest-moments.md): six fits and frozen evaluation complete. Standard deviation yields 207 captures / 96 false alarms; all three moments yield 206 / 76. Both reduce false alarms but lose capture. Independent report reconciliation is recorded alongside the reviewed results.
2. [Forest confirmation and CatBoost rescue](confirmation-rescue.md): three validation-frozen policies replayed and reconciled without new model training. Half budget yields 202 / 79; full budget and validation dominance both yield 205 / 83. None improves both measures.
3. [Protected forest confirmation](protected-confirmation.md): validation-zero-FP strong forest alerts bypass confirmation. All nine validation rules and later decisions reconcile; later flags are identical to the corresponding unprotected rules. No capture is recovered.
4. [Fixed forest/CatBoost blends](forest-catboost-blend.md): forest weights 25%, 50% and 75%, plus a forest-only control. The 75% blend catches 209 frauds with 103 false alarms and no period breach; the other blends also catch 209 but breach Period 1. Validation selects the forest-only control in all three periods, producing 208 / 101.
5. [Extra-randomized trees](extra-trees.md): six fits and one-time evaluation completed. Leaf 1 catches 206 frauds with 145 false alarms; leaf 5 catches 204 with 117. Both breach Period 1. Reject both as replacements.
6. [Unweighted original-row forests](unweighted-forest.md): six fits and one-time evaluation reconciled. Leaf 1 catches 209 with 235 false alarms; leaf 5 catches 207 with 267. Both breach Period 1. Removing weighting does not improve this daily-phase recipe under the ceiling.

These experiments preserve original models, source scores, the service and the separately retained candidate. All 188 tests pass. Canonical rules, configurations and decision notes were committed before later policy results. The 75% forest blend exceeds 208 captures within the ceiling but adds two false alarms. The goal remains active; no candidate has achieved both more capture and fewer false alarms than 208 / 101.

The user's clarified primary target is maximum validated recall subject to at most 0.1% genuine payments flagged; 100% recall is aspirational. The joint-improvement diagnostic remains useful but does not make 100% recall a pass condition. Per-period breaches are reported and rejected even when pooled FPR passes.

Next hypothesis, not implemented or measured: remove daily phase from the unweighted forest to test a weighting/time-representation interaction. First-window unweighted models assign more training impurity importance to phase, but this diagnostic does not establish a cause of later false alarms. The existing balanced no-time comparator is 207 / 89. Parameters and selection must be declared before later predictions, and previously frozen results preserved. Further results on these observed periods remain development evidence and need a new independent dataset before stronger claims.
