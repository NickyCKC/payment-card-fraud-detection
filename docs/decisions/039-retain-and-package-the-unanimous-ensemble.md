# Decision 039: Retain and package the unanimous ensemble

The observed unanimous recipe catches 209/251 frauds with 98 false alarms across three separately refitted development windows. Application work needs a concrete frozen model, rather than treating that pooled recipe result as one deployable model's result.

Retain the existing third-window forests at seeds 42, 7 and 19 and the corresponding CatBoost classifier, with their unchanged validation-selected member cutoffs. Do not retrain or reuse later labels to select new cutoffs. The retained window's recorded result is 61/75 frauds and 33/56,887 genuine alerts; only that result belongs to this single four-model artifact.

Export CatBoost in its native binary format to avoid requiring an experiment wrapper and its plotting/sampling/boosting imports during prediction. Prove all four retained score vectors and the resulting vote counts exactly match saved validation and evaluation outputs. Bind ordered inputs, model order, 75/25 weights, inclusive comparisons, unanimous vote requirement, runtime versions and model/scorer hashes in a new manifest. Preserve the previous single-forest candidate and synthetic policy unchanged.

Bundle models, scorer, feature transformer, pinned runtime requirements and attribution outside Git. Restore into an isolated directory and run the CLI in a fresh process. Reject corrupt archives, unsafe paths and attempts to overwrite different existing files. Package creation publishes only a complete archive after all members are written. Text integrity checks normalize Windows line endings where appropriate.

See the [serving guide](../ensemble-serving.md), [retention proof](../ensemble-retention-results.json) and [restoration proof](../ensemble-restoration-results.json). No new accuracy assessment or production deployment follows from successful packaging.
