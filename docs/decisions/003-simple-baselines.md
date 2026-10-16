# Decision 003: Simple baselines and validation thresholds

## Problem

Before adding spending-history features or complex models, establish what basic transaction information can achieve and measure the trade-off between caught fraud and genuine payments flagged.

## Alternatives

- Flag nothing: catches no fraud and provides no useful ranking.
- Use a hardcoded simulator amount threshold: exploits knowledge of the generator and would overstate the detector's discovery.
- Compare an amount-ranking rule with a small fitted model: provides an understandable reference and a first measured comparison.
- Start with boosting or deep learning: adds complexity before the evaluation pipeline is established.

## Choice and reason

Use amount as the first method's score. Choose its cutoff on validation data rather than copying the simulator's hidden fraud rule.

Use logistic regression with three features: amount and sine/cosine of time of day. The circular encoding keeps times just before and after midnight close together. Do not use customer IDs, terminal IDs, record IDs, elapsed date counters, labels, or simulator scenarios as numeric predictors. Histories will be added separately in Stage 4.

Standardize features using training means and scales only. Fit one regularized logistic model with fixed settings: C=1, L2 regularization, lbfgs optimizer, at most 1,000 iterations, and tolerance 1e-8. Fail if convergence is not reached. There is no hyperparameter search in this stage.

Use balanced class weights calculated exclusively from the training labels. This increases the contribution of scarce fraud cases to fitting; it does not resample validation data. Use the model's decision score for ranking, without claiming a calibrated fraud probability.

Before measuring results, define a primary validation false-positive limit of 1%, with 0.1% and 0.5% as sensitivity points. These are illustrative experimental limits, not measured customer requirements. For each method and limit, choose the threshold maximizing validation recall without exceeding the limit. Resolve ties by fewer false positives, then higher threshold. Equal scores are always treated together. A null threshold means flag nothing.

Report confusion counts, recall, precision, false-positive rate, review volume, and average precision (AP). AP summarizes the precision-recall curve using recall increments as weights; it is not trapezoidal PR area. Include approximate Wilson 95% intervals for individual rates, with explicit limitations below.

## Evidence

The reproducible measurements and checks are recorded in [baseline results](../baseline-results.md). The command reads only training and validation CSV files, verifies their manifest hashes and label eligibility, and writes local artifacts. It never opens the final-test CSV.

## Limitations

Thresholds are selected and assessed on the same validation sample, so these results are development estimates, not an independent final assessment. An observed validation false-positive limit is not guaranteed on future data. Wilson intervals assume independent binomial observations and a fixed threshold; transaction dependence and threshold selection violate that simplification. Treat them as descriptive count uncertainty, not evidence of a significant improvement. No interval for AP or cross-model difference is claimed.

The amount-based method may benefit from the simulator's amount-defined fraud even though its threshold is selected independently. Three features cannot express compromised-terminal histories or customer-specific changes. No claims about production performance, latency, or real-money savings are supported.

## Interview explanation

"I started with a rule based on payment amount and a simple logistic model using amount and time of day. I fitted scaling and class weights only on mature training data, then compared both methods at the same validation false-positive limits. This established whether more complexity helped before I added historical behavior."

## Implementation references

- [LogisticRegression: regularization and balanced class weights](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
- [Average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- [ROC thresholds and score comparison](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html).
