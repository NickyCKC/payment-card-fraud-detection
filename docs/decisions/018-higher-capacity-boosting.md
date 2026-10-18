# Decision 018: Test a fixed higher-capacity boosting bundle

## Problem and alternatives

The [conservative boosting comparison](../regularized-boosting.md) did not improve primary fraud capture. That does not establish that the learning family cannot help: depth 3, minimum child weight 5, and L2 regularization 10 can limit rare-pattern fits. Alternatives are further threshold adjustment, adding similar forests, increasing boosting capacity, or auditing the remaining hard feature patterns. Follow the predeclared next step in [optimization progress](../optimization-progress.md): test one higher-capacity bundle, then use its evidence to decide whether to move to a representation audit.

## Fixed intervention before fitting

Change maximum depth **3 to 6**, minimum child weight **5 to 1**, and L2 regularization **10 to 1**. Retain the 500-tree budget, learning rate 0.05, seed 42, 80% row/feature sampling, maximum leaf update 1, CPU histograms, and all other settings. Two variants differ only in training-derived positive weighting: 1, or the training genuine/fraud ratio. This is a capacity bundle; any difference cannot be attributed to one of its three changed parameters.

The [official XGBoost parameter documentation](https://xgboost.readthedocs.io/en/stable/parameter.html) explains how depth, child weight, and regularization constrain trees; it does not establish that the chosen values are optimal for this dataset. Deeper trees may fit rare patterns or overfit them. These are six fixed fits, not an open hyperparameter search.

Keep the original dataset, all inputs, the same three expanding windows, zero delay, and validation-only thresholds. Preserve the saved leaf-size-5 forest as the reference. The user-confirmed false-positive budget is **0.1% of genuine payments**. Retain explicit validation recall targets through 100% and separately labelled hindsight diagnostics; flagging everything cannot satisfy the joint objective. Freeze all new candidates before later predictions and preserve all older runs and the original service policy. Commands and evidence are in the [higher-capacity report](../flexible-boosting.md).

## Outcome

Both depth-6 candidates catch 195/251 frauds with 79 pooled false alarms, versus the forest reference's 207 and 94. All primary window FPRs remain under 0.1%, but neither model improves capture. Validation-full-recall thresholds need 74.61% and 58.43% pooled FPR. The fixed capacity bundle is not a solution; proceed to exact/nearby pattern diagnosis and a different representation. Six new fits, 18 comparison vectors, and 153 operating points reconciled. The model-milestone 118 tests passed; no original service change.
