# Decision 009: Controlled imbalance experiment

## Problem

Rare fraud makes overall accuracy a poor selection objective. Policy v1 used balanced class weights, but that alone does not show whether weighting helps or whether resampling is preferable.

## Alternatives and choice

Compare unweighted learning, balanced class weights, random majority undersampling, and ordinary SMOTE. Keep the existing 100-iteration histogram gradient-boosting settings, 12 ordered features, eligible training rows, seven-day delay, and validation period fixed. Only the imbalance intervention changes. Use sampling seeds 42, 43, and 44 for each stochastic method; fit each unchanged-data baseline once. Model random state remains 42 throughout: eight fits per complete run, no hyperparameter search.

Use a 1:1 fraud:genuine training ratio for both resampling methods as a transparent fixed comparison, not an asserted optimum. Undersampling retains all 702 frauds and selects 702 genuine examples. SMOTE retains the original 43,617 rows and adds 42,213 feature-space minority examples. Do not combine class weighting with resampling, which would change two interventions at once.

SMOTE chooses its five nearest minority neighbors in standardized feature space. Fit StandardScaler on eligible original training rows only. Inverse-transform only the added examples so all original feature rows remain bit-for-bit unchanged. Scaling defines neighbor distance; the classifier receives the original feature units. The unweighted and weighted classifiers receive identical original rows.

## Evaluation and limits

Reuse the validation threshold rule: maximize recall under each false-positive limit, then minimize false positives, then prefer the higher threshold. Report the primary 1% point, secondary 0.1%/0.5% points, fraud-class F1, average precision, ROC-AUC from continuous scores, confusion counts, review fraction, and separate sampling/fit times. F1 is reported at those thresholds; it is not separately maximized. All methods face the untouched natural validation class distribution. These are exploratory selection results, not another untouched test.

Ordinary SMOTE interpolates counts, flags, and dependent features. Measure necessary validity constraints without silently rounding or repairing. A violation does not prove the model cannot benefit from feature-space augmentation, but prevents claiming that the generated examples are realistic payments. SMOTENC could preserve binary categories yet still fail count, ratio, and time-encoding dependencies; it is not a complete fix. This initial experiment deliberately diagnoses ordinary SMOTE rather than inventing an unvalidated repair procedure.

The three seeds describe sampling variability on the same period, not independent evaluations or confidence intervals. Resampling also changes the effective meaning of leaf-size regularization and training size; the fixed-configuration comparison cannot establish each technique's best possible performance.

## Evidence and outcome

See [the reviewed results](../imbalance-comparison.md) and [machine-readable evidence](../imbalance-results.json). The class-weighted baseline exactly reproduces the previously reviewed average precision and every operating point. Two complete runs reproduce all eight validation score vectors, operating points, resampling metadata, and precision-recall curves exactly; measured times vary.

No method is promoted and no frozen file is modified. The result motivates checking the unweighted alternative across chronological development windows. Ordinary SMOTE shows modest metric gains but all added rows fail at least one audited feature constraint. Undersampling is less stable across the three seeds. Policy v1's model, threshold, source fingerprints, and completed final result remain verified.

## Sources

- [Imbalanced-learn: oversampling and interpolation](https://imbalanced-learn.org/stable/over_sampling.html).
- [Imbalanced-learn: resampling leakage](https://imbalanced-learn.org/stable/common_pitfalls.html).
- [Scikit-learn: histogram gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).
