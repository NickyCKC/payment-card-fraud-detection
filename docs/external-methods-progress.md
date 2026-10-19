# External implementation goal progress

## Objective and agreed constraints

Explore other people's implemented solutions, apply their approach to the payment-card fraud project, and measure feasibility. This new goal is active. It builds on the completed 24-policy recommendation without reopening or overwriting its frozen artifacts. Use the same original card dataset, zero simulated label delay, chronological matched comparisons, and at most 0.1% genuine-payment FPR in each period. Full capture remains aspirational.

## Concrete scope

Two source-pinned implementation paths: Hugo Matalonga's LightGBM/row-statistics/feature-selection recipe and Gabriel Preda's previously untested CatBoost section. Reproduce both source-native modeling paths separately, then apply both to the common chronological benchmark. Apply Hugo's preprocessing to the current forest as a third transfer control. The new code independently implements these paths; it does not claim full-notebook or historical byte-equivalent execution.

- [x] Inspect earlier reproductions and avoid relabeling them as new experiments.
- [x] Research public implementations; verify source versions, dataset links, licensing, code cells and model constants.
- [x] Pin optional dependencies without changing core frozen versions; verify imports, toy fits, pip check and existing model integrity.
- [x] Implement training-only row statistics/correlation selection and verify that classifier fitting retains all training rows.
- [x] Implement native split/default-decision reproductions and predeclare nine matched chronological fits.
- [x] Complete and reconcile both native recipe runs, preserving their distinct populations and metric semantics.
- [ ] Complete nine chronological fits and freeze every model/threshold before later predictions.
- [ ] Evaluate once, independently reconcile score vectors and constraints, and compare to the preserved reference.
- [ ] Explain technical feasibility, FPR eligibility, any measured benefit of transfer, limitations and resulting adoption decision.
- [ ] Verify project checks and unchanged frozen candidates, commit and push the completed evidence.

## Current authoritative state

Both source-native recipe runs completed and independently reconcile. Hugo's final LightGBM path catches 79/98 frauds with five false alarms on its 56,962-payment stratified test. Preda's CatBoost catches 73/102 with four false alarms on its 45,569-payment validation population. Native default decisions, hard-prediction metric semantics and continuous-score metrics are kept separate. Full 500-tree budgets are preserved; no Python training warnings were recorded. All 171 local tests pass.

The matched chronological fit process is live, with verified checkpoints for the completed models. Its fixed configurations and nine-fit budget are unchanged. No new chronological evaluation has begun. On continuation, inspect the actual process/session and logs; resume fitting from verified checkpoints only if the process is terminal/missing, never merely because an observation timed out. Source snapshots, model binaries, row-level scores and logs stay ignored.

The turn makes progress through new source inspection, implementation, verified native outcomes and ongoing matched real-data fits. There is no blocking condition. The [implementation report](external-recipe-transfer.md) holds source provenance, commands, native metrics and the eventual transfer decision.
