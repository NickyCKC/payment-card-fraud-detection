# Decision 017: Test a different regularized learner

## Reasoning and alternatives

The [leaf experiment](../forest-leaf-experiment.md) reduced primary false alarms slightly but left 44 missed frauds. Its full-recall operating points require unacceptable false-positive rates. Further forest smoothing alone has weak support. Alternatives include a larger forest search, an ensemble of highly overlapping alerts, a different representation, and regularized gradient boosting. Choose a small XGBoost comparison to test a different learning method before widening the search.

Use the verified saved leaf-size-5 forest as the reference. Fit two fixed XGBoost configurations in each of the same three windows: unweighted, and positive weighting equal to the training genuine/fraud ratio. All other parameters are identical: 500 trees, depth 3, learning rate 0.05, minimum child weight 5, L2 regularization 10, 80% row and feature sampling, and maximum leaf update 1. Use CPU histograms, four fit threads, seed 42; score with one thread. No resampling, feature changes, evaluation sets during fitting, early stopping, or hyperparameter search.

These are explainable starting settings, not externally proven optimal values. Shallow trees and regularization limit complexity, and small learning steps accumulate evidence gradually. Class weighting tests whether emphasizing rare fraud improves the trade-off rather than assuming weighting always helps. The [official parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html) describes positive weighting for imbalance, conservative leaf updates, histogram training, and regularization. The [official installation guide](https://xgboost.readthedocs.io/en/stable/install.html) documents binary Python distributions. These sources motivate mechanisms, not a claimed performance outcome here.

## Environment and evaluation

Pin XGBoost 3.4.1 in a separate `requirements-boosting.txt`. PyPI metadata records Apache-2.0 and a Python >=3.12 requirement. The Windows AMD64 wheel SHA-256 is `2d30fa513673101f542fdcbd18f30c8f96c064046f798635ac08663e9969f81b`. Installation used `--no-deps` so the original frozen dependency versions were not changed; `pip check` and a tiny real fit succeeded. The package is not vendored or redistributed.

Six new fits. Preserve the original 30 inputs, chronological groups, zero delay, validation FPR ceilings, and recall targets from the preceding experiment. Derive class ratios from each training partition only. Freeze all new thresholds before predicting any new evaluation rows. Compare primary metrics, actual FPR breaches, validation-frozen high-recall costs, and separately labelled hindsight full-recall limits. Reference scores are already observed and reused; this is development on explored data, not a fresh final assessment. Keep the original v1 service untouched. Results and commands belong in the [boosting report](../regularized-boosting.md).

## Outcome and continuing target

The user confirmed a maximum 0.1% genuine-payment false-positive rate as the final budget. Under the primary validation-selected policies, the reference caught 207/251 frauds with 94 false alarms, unweighted XGBoost 199 with 81, and weighted XGBoost 201 with 115. All primary window FPRs are below 0.1%, but no model captures all fraud. The unweighted validation-full-recall policies catch 251/251 only at a pooled 59.90% FPR; the weighted policies catch 248/251 at 61.77%. Both fail the joint objective. The 153 operating points and 18 vectors reconciled; all 118 tests passed. Retain the forest reference and next test a declared higher-capacity boosting configuration rather than treating these conservative settings as the best achievable learner.
