# Joint capture and false-alarm improvement

The active objective is to explore experiments that increase fraud caught and reduce false alarms. The unchanged comparison reference catches 208/251 frauds and flags 101/170,635 genuine payments. Strict joint improvement means more capture and fewer false alarms on identical rows, with at most 0.1% FPR in every chronological period. Partial tradeoffs are reported separately. Data remains previously explored development data with zero simulated label delay; no fresh-final or production claim is intended.

## Current experiments

1. [Moment-only forest additions](forest-moments.md): six fits and frozen evaluation complete. Standard deviation yields 207 captures / 96 false alarms; all three moments yield 206 / 76. Both reduce false alarms but lose capture. Independent report reconciliation is recorded alongside the reviewed results.
2. [Forest confirmation and CatBoost rescue](confirmation-rescue.md): three validation-frozen policies replayed and reconciled without new model training. Half budget yields 202 / 79; full budget and validation dominance both yield 205 / 83. None improves both measures.

Both hypotheses preserve original models, source scores, the service and the separately retained candidate. All 178 tests pass. Canonical rules, configurations and decision notes were committed before later policy results. No new candidate exceeds the reference's 208 captures within the ceiling. The goal remains active; these tradeoffs do not establish joint improvement.

The user's clarified primary target is maximum validated recall subject to at most 0.1% genuine payments flagged; 100% recall is aspirational. The joint-improvement diagnostic remains useful but does not make 100% recall a pass condition. All new policies satisfy the ceiling in every chronological period.

Next hypothesis, not implemented or measured: preserve very confident forest alerts while using CatBoost only to confirm marginal forest alerts and rescue strong disagreements. Any protection cutoff and gate thresholds must be chosen on validation before replay. This would test whether blanket confirmation unnecessarily discards useful forest decisions. Further results on these observed periods remain development evidence and need a new independent dataset before stronger claims.
