# Decision 022: Isolate the strongest forest's elapsed-time representation

## Problem and intervention

The [genuine-score calibration](../genuine-score-calibration.md) alternatives add detections but breach the user's 0.1% genuine-payment FPR budget. Further similar learners have not beaten the saved leaf-5 forest. Test a feature hypothesis directly in that strongest learner instead of raising the permitted false-positive rate.

Compare the preserved reference with two stateless input views: remove absolute elapsed `Time`, or replace it with sine/cosine at a fixed period of 86,400 seconds. Keep all original PCA components and raw amount values unchanged; no logarithm, scaling, resampling, or class/outcome-derived transform. The periodic phase is relative to the first dataset transaction, **not verified local hour-of-day**. It tests a repeatable daily position rather than an ever-increasing dataset-start clock; daily repeatability itself is a hypothesis with only two observed days.

Copy the exact reference forest parameters: 300 trees, minimum leaf size 5, balanced class weights, seed 42, and existing defaults. The no-time view has 29 inputs and the cyclic view 31. The feature-set change also changes how randomized trees encounter features; a small difference cannot by itself establish a causal time effect. No unseen future summary or label enters these representations.

Fit six fixed candidates across the same chronological windows with zero delay. Preserve the 0.1% primary validation ceiling and all previous recall-cost targets. Freeze every new model/threshold before later predictions; report actual FPR breaches by period. The original service, historical sources, and completed assessments are unchanged. The [time-view report](../forest-time-views.md) records commands, measurements, and limitations. The continuing joint objective is not replaced by a lower-recall or higher-FPR target.
