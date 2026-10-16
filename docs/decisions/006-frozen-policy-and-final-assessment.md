# Decision 006: Freeze the decision policy before final assessment

## Problem

Model selection and threshold tuning used validation outcomes. A credible final assessment requires fixing those choices before reading final-test rows and preserving the observed result without test-driven tuning.

## Alternatives

- Tune a threshold on the final period: would turn the final test into more validation data.
- Refit on validation: would change the selected system and violate this experiment's fixed training protocol.
- Freeze the existing selected model and threshold, then assess once: preserves the declared evaluation rules.

## Choice and reason

Choose the third option. Policy v1 uses the existing gradient-boosting artifact and its validation-selected threshold, 0.8649648578340251. Scores at or above the threshold receive a simulated `review` action; lower scores receive `approve`. Neither action affects a real payment.

The score remains an uncalibrated classifier ranking score. Do not present it as a fraud probability. Probability calibration is unnecessary for this score-threshold demonstration and is not fitted using the final test. No monetary cost or savings model is invented.

Freeze the exact model bytes, ordered feature names, parameters, threshold, evaluation protocol, dependency versions, source configurations, and feature/evaluation code fingerprints. Preserve the existing model without retraining. Before freezing, load it and verify its predictions and operating-point metrics against recorded validation artifacts.

Commit the frozen policy and assessment code before opening final-test rows. Before assessment, verify fingerprints and runtime versions. Use an exclusive local attempt marker to reject accidental repeated runs. This is an operational guard, not a tamper-proof access control: someone could deliberately remove local files. If an attempt fails after opening data, preserve its record and investigate rather than silently treating a new run as untouched.

## History and outcomes

Replay all partitions chronologically, including the seven-day post-validation waiting period. Continue observing transactions and admitting labels only when their seven-day delay has elapsed, strictly before the current decision. Past test labels may update the predefined terminal history once mature, as the original protocol allowed. Model parameters, preprocessing, features, and threshold stay fixed.

Score only February 22 through March 1, 2026 as final-test predictions. Report outcomes retrospectively as of March 9, when all labels from that period are mature under the assumption. Report fraud caught/missed, genuine payments flagged/passed, precision, recall, false-positive rate, review volume, average precision, and descriptive rate intervals. Do not choose new thresholds or compare new candidates on the test.

## Verification before final access

Tests cover exact threshold equality, invalid scores, artifact changes, Git line-ending normalization, exclusive attempt claims, full-period replay, waiting-gap inclusion, and partition integrity. Tests use small temporary examples, not the real final-test records. The existing data, history, baseline, and comparison tests must remain passing.

Text fingerprints normalize Windows CRLF to LF for `.py`, `.json`, and `.txt` files; CSVs and model binaries use bytewise SHA-256. This preserves content checks across Git line-ending settings without ignoring substantive changes.

## Evidence and limitations

The completed assessment is recorded separately in [final assessment](../final-assessment.md), linked to the committed policy hash and source commit. It caught 268 of 375 frauds and flagged 174 genuine payments. The observed 1.18% false-positive rate exceeded the 1% validation target; that result was preserved without changing the policy. No final-test-driven changes to the policy are authorized by this procedure.

The fixed environment and fingerprints detect accidental artifact drift but do not prove production safety. The model binary remains a local ignored artifact and must be retained for exact policy verification and later serving. One synthetic time period cannot establish real-card performance, and delayed/complete labels remain simplified assumptions. A future revised system needs a new honest evaluation protocol rather than reusing this test as fresh evidence.

## Interview explanation

"After selecting the model on validation data, I froze the existing model, feature code, and decision threshold before final testing. I replayed the waiting period to preserve history, respected delayed labels, and measured the chosen system without refitting it. I kept the final outcome even if it missed the validation target."
