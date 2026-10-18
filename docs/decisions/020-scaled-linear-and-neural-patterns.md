# Decision 020: Test scaled linear and neural payment patterns

## Hypothesis

The [feature audit](../feature-pattern-audit.md) found many missed frauds near earlier genuine examples under one unsupervised geometry, without exact observed label conflicts. Further similar trees did not improve capture. Test a different representation and learning bias: a balanced linear logistic model and a small balanced multilayer perceptron. This is a new representation/learner bundle; it cannot isolate a single cause of any improvement.

## Fixed choices before fitting

- Use all existing chronological row partitions, the original labels, zero delay, and the confirmed 0.1% FPR budget. Preserve the saved leaf-5 forest as the reference.
- The new pipeline drops absolute elapsed `Time`, retains V1–V28, replaces nonnegative `Amount` with `log1p(Amount)`, then fits `StandardScaler` on training rows only. Dropping elapsed time avoids relying on a dataset-start clock as a transferable payment pattern. The logarithm compresses the amount tail and keeps zero defined. This gives 29 features. No outcome, identifier, future statistic, or test-fitted transform enters the pipeline.
- Logistic regression: C=1, L-BFGS, balanced training classes, up to 1,000 iterations, seed 42. This supplies a simple joint linear boundary after the transformed inputs.
- Neural model: two ReLU hidden layers of 64 and 32 units, Adam, learning rate 0.001, L2 alpha 0.01, batch size 1,024, seed 42. Run a fixed 100-epoch budget, no early stopping and no evaluation data supplied to fitting. Balance each training class with sample weights N/(2*class_count), keeping average weight 1. Capture training loss and convergence warnings; reaching the budget is not a convergence claim.
- Six fixed fits, using four fit threads and one scoring thread. No resampling or new dependency. The [official logistic documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) describes balanced class weighting; the [official MLP documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html) documents sample-weight support in the installed version. These document API mechanisms, not expected accuracy.
- Freeze all fitted pipelines, validation FPR thresholds, and validation recall targets before later predictions. Report actual primary FPR breaches and full-recall costs. Preserve the warning that hindsight full-recall thresholds are diagnostics only. No existing service or completed assessment is changed.

The network may overfit rare examples, extrapolate poorly, or yield unstable scores; the feature change itself may remove useful timing information. Only measurements can justify retaining either candidate. This is continuing development on a fully explored two-day dataset. Commands and outcomes are in the [pattern classifier report](../pattern-classifiers.md).

## Outcome

Logistic catches 176/251 frauds with 126 false alarms, neural 170 with 86, versus the reference forest's 207 and 94. Both new candidates exceed the 0.1% FPR ceiling in Window 1. The neural model reaches its fixed 100-epoch budget with convergence warnings in all windows; retain these warnings and do not infer that this is the best possible neural fit. These configurations do not advance the objective. All 18 comparison vectors and 153 operating points reconciled; the 128-test milestone passed. Proceed to an isolated genuine-score calibration comparison before another model-family search.
