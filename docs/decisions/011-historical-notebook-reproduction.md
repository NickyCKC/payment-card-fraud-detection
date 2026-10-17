# Decision 011: Reproduce the requested notebook evaluation

## Request and scope

The user explicitly requested the author's implementation and evaluation choices despite previously discussed concerns, with no simulated delayed fraud. The user selected the original dataset plus a matched comparison. This separate historical experiment therefore deliberately follows the notebook's full-data scaling, filtered balanced subset, model searches, resampling placement, reused estimator references, and original metrics. It does not replace the project's chronological protocol or policy v1.

## Method

Pin version 70's source text by SHA-256 and use the original 284,807-row credit-card CSV from the official TensorFlow tutorial's mirror, verified by SHA-256 and the original dataset size. Execute every original code cell in order, including the exploratory plots, learning curves, model searches, and both 20-epoch neural networks. Record each cell's output, duration, and compatibility substitutions. Preserve unseeded random operations; do not choose a global seed to improve results. Published numerical identity is not promised because the source has unseeded operations and does not lock its historical dependencies.

Use a separate Python 3.11 environment with compatible pinned libraries. The original Python 3.13 frozen environment remains intact. Necessary source substitutions are restricted to the local CSV path, `fit_sample` to `fit_resample`, SMOTE's `ratio` to `sampling_strategy`, the removed Keras Dense import path, Adam's `lr` to `learning_rate`, and `predict_classes` to argmax of the same model's predictions. Record actual completion or failure; never silently change an unsuccessful model search or repair mislabeled/misaligned evaluations.

## Comparison

The original dataset has 30 predictive columns but no customer or terminal identifiers. Our 12-feature frozen artifact cannot score it. Retrain the selected histogram gradient-boosting family with its existing fixed hyperparameters on each of the author's supplied training matrices: original natural distribution, full SMOTE matrix, and the filtered small subset. Use default predicted classes and the author's test populations. This isolates the classifier change within each matched setup; it is not a test of the complete API/history system. No seven-day delay or synthetic payment data enters these runs.

Keep small balanced-test metrics separate from original naturally imbalanced-test metrics. Preserve the original accuracy, precision, recall, F1, ROC, and precision-recall evaluations. Supplemental matched evaluations use the same metrics and explicitly identify their population. Record the overlap between the small training subset and original test rows rather than repairing it. A score on this dataset cannot establish superiority over the existing synthetic final assessment.

## Artifacts and integrity

Original/adapted notebooks, datasets, model outputs, figures, row-level scores, and environment remain ignored. Track the runner, compatibility tests, dependency lock, source/data attribution and hashes, and reviewed aggregate results. Preserve the notebook's Apache 2.0 attribution. Verify policy v1 in its own environment before and after the separate experiment. Do not overwrite its model, threshold, dependencies, or final results.
