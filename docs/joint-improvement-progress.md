# Joint capture and false-alarm improvement

The active objective is to explore experiments that increase fraud caught and reduce false alarms. The unchanged comparison reference catches 208/251 frauds and flags 101/170,635 genuine payments. Strict joint improvement means more capture and fewer false alarms on identical rows, with at most 0.1% FPR in every chronological period. Partial tradeoffs are reported separately. Data remains previously explored development data with zero simulated label delay; no fresh-final or production claim is intended.

## Current experiments

1. [Moment-only forest additions](forest-moments.md): retain all 31 reference inputs and append PCA standard deviation or three PCA moments. Six model fits and their validation decisions have completed; later evaluation/reconciliation is pending. This isolates a useful part of the prior full feature bundle without dropping original signals.
2. [Forest confirmation and CatBoost rescue](confirmation-rescue.md): use two monotone CatBoost thresholds around the fixed forest decision. Three predeclared policies use half/full false-alarm calibration budgets or validation dominance with a baseline fallback. Implementation and exhaustive small-data checks pass; real-score freezing/replay is pending. No new model training is needed.

Both hypotheses preserve original models, source scores, the service and the separately retained candidate. All 174 tests passed before the gate checks were added; the four additional gate tests also pass. Canonical rules, configurations and decision notes are committed before later policy results. Keep the goal active unless evidence actually supports the requested outcome; do not present a one-sided tradeoff as improvement of both measures.
