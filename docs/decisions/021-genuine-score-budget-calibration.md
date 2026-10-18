# Decision 021: Compare genuine-only threshold calibration

## Reasoning

The scaled linear/neural models did not outperform the reference and breached the 0.1% FPR ceiling in one period. Before adding more learners, test whether the saved leaf-5 forest leaves useful alert capacity unused. Its original rule maximizes validation fraud recall within the ceiling and then minimizes false positives, which can select a high threshold even when a lower threshold would retain the same validation recall. That tie-break is conservative; it is not the only defensible decision policy for the user's budget.

## Fixed policies

Preserve the original primary thresholds and compare two genuine-only alternatives on the same saved score vectors. Neither retrains or changes the classifier:

1. **Empirical budget:** with n genuine validation scores and alpha=0.001, allow K=floor(n*alpha) exceedances. Set the threshold just above the descending score at zero-based position K. Quantized ties can leave the budget underused.
2. **NP-inspired guarded budget:** with delta=0.05, choose the largest K such that P[Binomial(n,alpha)<=K] <= delta, and use the same boundary convention. This is the descending-rank equivalent of the order-statistic threshold in [Tong, Feng and Li (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/). The paper assumes independently trained scores and appropriate independent calibration observations; this is not an unconditional time-drift guarantee.

For both, convert saved probabilities to float64 and use the next representable float above the boundary so the project's inclusive `>=` rule implements strict boundary exceedance. This also avoids float32 underflow at zero. All nine decisions (original and two alternatives across three windows) freeze before the replay phase. Threshold selection uses genuine validation scores only, never evaluation labels. Keep the original source files and service policy unchanged.

## Interpretation limits

This is a retrospective development comparison on scores already observed in preceding studies. The reference model itself has been selected using explored data, and sequential transactions need not be independent or stationary. The reported binomial tail is therefore a **nominal mathematical quantity**, not a valid new 95% certificate for these future periods. Report actual FPRs and every breach; do not use pooled compliance to hide a failing period. No new classifier fitting or prediction is required. The [calibration report](../genuine-score-calibration.md) records commands, frozen decisions, measured trade-offs, and checks. The continuing objective remains full fraud capture with at most 0.1% genuine payments flagged.

## Outcome

Original thresholds catch 207/251 frauds with 94 false alarms. Both alternatives catch 210, but empirical calibration produces 289 false alarms (0.16937% FPR) and the guarded method 227 (0.13303%). Each breaches the 0.1% budget in Windows 1 and 3. Retain the original thresholds; the three extra detections do not justify violating the user's constraint. Nine operating points independently recounted, source artifacts preserved, and all 133 tests passed. Next isolate the forest's absolute-time representation rather than silently spend more false alarms.
