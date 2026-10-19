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
- [ ] Complete and reconcile both native recipe runs, preserving their distinct populations and metric semantics.
- [ ] Complete nine chronological fits and freeze every model/threshold before later predictions.
- [ ] Evaluate once, independently reconcile score vectors and constraints, and compare to the preserved reference.
- [ ] Explain technical feasibility, FPR eligibility, any measured benefit of transfer, limitations and resulting adoption decision.
- [ ] Verify project checks and unchanged frozen candidates, commit and push the completed evidence.

## Current authoritative state

Sources are available locally at pinned hashes; the new libraries and six focused checks pass. Native row counts match source choices: Hugo train 227,845/394 frauds and test 56,962/98; Preda train 182,276/290 and validation 45,569/102, with its test unused. No source-native or matched real-data model fits have yet completed for this new study. The [implementation report](external-recipe-transfer.md) holds commands and protocol details. Source snapshots, model binaries, row-level scores and logs stay ignored.

The preceding goal turn completed the earlier selection and retained-model task. This turn makes progress on the new goal through source inspection, implementation and verified protocol preparation. There is no blocking condition. A fit/evaluation is not considered running unless its live process/session is confirmed.
