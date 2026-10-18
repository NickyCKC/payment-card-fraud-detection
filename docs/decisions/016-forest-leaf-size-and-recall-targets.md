# Decision 016: Test leaf smoothing and measure the full-recall gap

## Objective and intervention

The continuing objective is to find a strong card-fraud solution with low false-positive rates and, if achievable, capture every fraud. The [error diagnosis](../temporal-error-analysis.md) found 44 missed frauds, including 14 zero scores and 42 cases missed by all three existing models. A small threshold reduction or simple ensemble did not address the main gap. Test weighted forest minimum leaf sizes **5 and 20**, retaining the saved leaf-size-1 reference. Larger leaves require more training evidence in each final tree partition; this may improve generalization but can also blur rare patterns and increase false alarms.

Keep 300 trees, seed 42, class weighting, all original inputs, training/validation/evaluation windows, and zero label delay unchanged. Six new fits: two variants for each of the three existing windows. Read and verify the saved reference; do not refit or overwrite it. All new models and validation thresholds freeze before any new evaluation predictions. Checkpoints bind source, parameters, dependencies, dataset, windows, and the reference run. No original v1 service or final-assessment changes.

## Operating targets and integrity

Primary validation FPR ceiling remains 0.1%, with 0.01%, 0.5%, and 1% secondary limits. Additionally choose the highest validation threshold attaining 90%, 95%, 99%, and 100% recall. Apply these thresholds unchanged to later rows. Report whether the intended recall transfers, with its false-positive cost. With 33–91 validation frauds, 99% and 100% targets can coincide; do not imply fine-grained certainty from sparse labels.

Also compute the minimum observed evaluation FPR needed for full recall under each fitted ranking, using the lowest fraudulent evaluation score. This uses evaluation labels and is **hindsight diagnosis only**, not an eligible threshold or deployable result. Separating it from validation-frozen outcomes quantifies the remaining gap without presenting a tuned evaluation threshold as success. Zero-score frauds can make full recall require flagging every genuine transaction under `>=` semantics.

The dataset is already explored and is only two days long. Further improvements are development evidence, not a fresh final estimate, and cannot guarantee future fraud capture. Report the full trade-off and actual ceiling breaches; keep the continuing objective active unless evidence genuinely supports its full scope. Exact sources, reproducible commands, outcomes, and remaining work are recorded in the [leaf experiment report](../forest-leaf-experiment.md) and [optimization progress](../optimization-progress.md).

## Outcome

Leaf sizes 1, 5, and 20 all caught 207/251 frauds at their validation-frozen primary settings, with 98, 94, and 106 false alarms respectively. Leaf 5's pooled F1 rises from 0.7446 to 0.7500, but its false alarms worsen in two of three windows. No additional fraud capture was achieved. Full validation recall requires threshold zero for each model/window and flags every genuine evaluation payment. Even leaf 20's hindsight full-evaluation-recall diagnostic needs 44.70–64.36% FPR. The requested objective remains unachieved; proceed to a different regularized learner instead of treating leaf smoothing or flagging everything as completion. All 114 tests passed; 18 score vectors and 153 operating points reconciled.
