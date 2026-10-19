# External implementation goal progress

## Objective and agreed constraints

Explore other people's implemented solutions, apply their approach to the payment-card fraud project, and measure feasibility. This study has completed its source research, applications and feasibility assessment; completion evidence is recorded below. It builds on the completed 24-policy recommendation without reopening or overwriting its frozen artifacts. Use the same original card dataset, zero simulated label delay, chronological matched comparisons, and at most 0.1% genuine-payment FPR in each period. Full capture remains aspirational.

## Concrete scope

Two source-pinned implementation paths: Hugo Matalonga's LightGBM/row-statistics/feature-selection recipe and Gabriel Preda's previously untested CatBoost section. Reproduce both source-native modeling paths separately, then apply both to the common chronological benchmark. Apply Hugo's preprocessing to the current forest as a third transfer control. The new code independently implements these paths; it does not claim full-notebook or historical byte-equivalent execution.

- [x] Inspect earlier reproductions and avoid relabeling them as new experiments.
- [x] Research public implementations; verify source versions, dataset links, licensing, code cells and model constants.
- [x] Pin optional dependencies without changing core frozen versions; verify imports, toy fits, pip check and existing model integrity.
- [x] Implement training-only row statistics/correlation selection and verify that classifier fitting retains all training rows.
- [x] Implement native split/default-decision reproductions and predeclare nine matched chronological fits.
- [x] Complete and reconcile both native recipe runs, preserving their distinct populations and metric semantics.
- [x] Complete nine chronological fits and freeze every model/threshold before later predictions.
- [x] Evaluate once, independently reconcile score vectors and constraints, and compare to the preserved reference.
- [x] Explain technical feasibility, FPR eligibility, any measured benefit of transfer, limitations and resulting adoption decision.
- [x] Verify project checks and unchanged frozen candidates, commit and push the completed evidence.

## Completed evidence and decision

Both source-native reproductions independently reconcile: Hugo catches 79/98 with five false alarms on its stratified test; Preda catches 73/102 with four on its separate validation population. Source-native default decisions and hard-prediction metric semantics are retained. Nine matched chronological fits preserve original source budgets, freeze all decisions before later predictions, and compare the two source recipes plus a feature-transfer forest with the current reference.

Matched results: Hugo LightGBM catches 197/251 with 75 false alarms; Preda CatBoost catches 206 with 120; transferred features on our forest catch 207 with 122 and breach Period 1's 0.1% ceiling. The reference remains 208 with 101 and no breach. Both source boosting recipes are technically and empirically budget-feasible; neither improves the recall-first criterion. The tested feature-transfer bundle is not eligible.

A wrapper serialization issue discovered during timing was corrected through separate canonical-module copies while preserving frozen originals. All nine copies load independently and match all 18 saved score vectors bit for bit. CatBoost's local single-row pipeline snapshot is substantially faster (0.58 ms median / 2.43 ms p95) than the reference in the same run (23.41 / 80.28 ms), making it a useful latency tradeoff if operational priorities change. These are not full-request or production guarantees.

The [completed implementation report](external-recipe-transfer.md) records source provenance, transformations, native/matched metrics, per-period breaches, persistence correction, timings, commands and the adoption decision. All 171 tests pass; the original frozen models verify unchanged.

## Completion audit

| Objective requirement | Authoritative evidence |
| --- | --- |
| Explore implementations by other people | Two linked Kaggle sources, versions/hashes/cells, source literal checks, dataset linkage and licenses |
| Apply their approaches to our solution | Independently implemented source modeling paths, two native runs, nine matched fits, and direct Hugo-feature transfer to our existing forest |
| Establish feasibility through actual execution | Persisted models, native score reconciliation, identical temporal partitions, frozen thresholds, 24 matched score vectors and 204 independently checked operating points |
| Evaluate agreed false-positive constraint and capture | Per-period counts show two source recipes eligible, the transfer forest ineligible, and no recall-first improvement over the reference |
| Include relevant practical tradeoffs | Checked portable models, fresh-process loads, exact prediction consistency and a controlled local single-row pipeline comparison |
| Preserve project integrity and make results reviewable | Original models/services verify, data/binaries/row scores/logs are ignored, source attribution and 171 tests pass, and evidence is committed/pushed |

The goal is answered: the two source recipes are feasible alternatives with measured tradeoffs; the tested feature bundle should not replace the current forest. No claim is made that every public implementation was tested, that these are full historical notebook executions, or that the data establishes production/future-period performance. No further experiment is required to support this bounded feasibility conclusion.
