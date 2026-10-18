# Decision 013: Compare candidates under a shared chronological protocol

## Problem and alternatives

The [community survey](../kaggle-community-survey.md) reproduced useful methods, but each notebook used different rows, class proportions, or decision thresholds. Its scores cannot establish an overall winner. Alternatives were more notebook reproductions, another random split, or a common chronological benchmark. Choose the common benchmark to compare the three strongest practical candidates under the same conditions.

## Fixed choices before fitting

- Use the original, fingerprinted `creditcard.csv`, with **zero label delay** as requested. No customer or terminal history can be constructed because those IDs are absent. This does not modify the original synthetic system's seven-day assumption.
- Stable sort by `Time`; split near 60% training, 20% validation, 20% later evaluation. Move each boundary to the start of its timestamp group so simultaneous transactions never span partitions. All candidates receive exactly the same rows and the same 30 original inputs, including `Time` and `Amount`; never `Class` or row IDs.
- Keep the existing weighted histogram gradient boosting configuration. Compare Dobal's 300-tree class-weighted random forest and 300-tree random forest trained with full-balance SMOTE, seed 42. No hyperparameter search. Use the current shared environment, rather than mixing legacy and current library versions. This is a new comparison of those configurations, not another exact notebook execution.
- SMOTE sees training arrays only. Keep the notebook's unscaled inputs and five neighbors; adding scaling would change the method under comparison. This also retains its limitation: distances can be dominated by `Time` and `Amount`, and artificial rows need not represent plausible payments.
- Primary validation false-positive limit: **0.1%**. Secondary limits: 0.01%, 0.5%, 1%. These are comparison settings, not a business-approved budget. Maximize validation recall within each limit; break ties with fewer false positives then higher threshold. Scores are explicitly positive-class probabilities, alerts use `score >= threshold`.
- Freeze all thresholds and fitted model hashes before evaluation. Name a validation recommendation using primary recall, fewer false positives, then declared candidate order. Apply thresholds unchanged to later rows, even if later false-positive rates exceed the validation limit. No automatic policy promotion.
- Use completed model checkpoints, verified against data, source, dependency, split, and configuration fingerprints. A changed experiment must use a separate directory. Run evaluation once per frozen experiment.
- Measure warmed model prediction on identical prebuilt inputs with one computation thread and forest `n_jobs=1`, randomized candidate order, three rounds, batch sizes 1 and 128. Exclude model loading, features, thresholding, I/O, network, and API handling. Fit forests with four workers; timings describe scoring only.

## Evidence and limits

Implementation and results are linked in the [common benchmark report](../common-benchmark.md). The dataset has already been explored in earlier experiments. The later block is a development evaluation, **not a newly untouched final test**. One seed and one two-day sample do not establish robustness to future fraud patterns. All labels are treated as available at each chronological boundary with no delay; this deliberately omits real investigation lag. Sampling-based confidence intervals assume independent rows, which payments may violate. The existing frozen v1 model, policy, and final assessment remain unchanged.

## Outcome

All three fixed fits completed. The validation rule selected histogram gradient boosting: 45/57 frauds with 18 false alarms, versus weighted forest 45/57 with 50 and SMOTE forest 44/57 with 23. On later rows, boosting caught 58/75 with 17 false alarms, weighted forest 62/75 with 49, and SMOTE forest 60/75 with 30. All stayed below the primary 0.1% FPR ceiling. Boosting had the best primary F1 and lowest measured prediction latency; the weighted forest had the highest recall and AP. Secondary limits expose further trade-offs and two strict-limit breaches, so there is no universal winner. Keep boosting as the validation-selected development baseline; promote nothing to v1. Six saved score vectors reconciled and all 93 tests passed.
