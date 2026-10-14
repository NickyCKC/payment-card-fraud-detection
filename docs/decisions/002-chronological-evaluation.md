# Decision 002: Time splits and delayed labels

## Problem

A fraud detector predicts future transactions. Randomly mixing earlier and later transactions could give training information that would not have existed when a prediction was made. Simulator labels also exist immediately in the CSV, whereas an operational system may learn outcomes later.

## Alternatives

- Random splitting: simple, but fails to simulate predicting later transactions.
- Time splitting with immediate labels: preserves time order but assumes instant feedback.
- Multiple rolling periods: stronger coverage of changing conditions, but adds cost and complexity before baselines exist.
- One chronological split with explicit delayed feedback: clear, testable starting point.

## Choice and reason

Use the final option with a seven-day assumed delay. Allocate the first 30 days before fitting, the next 15 to validation, seven to let validation labels mature, and the last eight to final testing. Only approximately the first 23 days qualify for supervised training at the initial fit time.

The allocation gives training the largest labeled sample and enough validation examples for initial model and threshold comparisons. Waiting after validation makes the selection process consistent with delayed feedback. Keep the selected model fixed for the final period so we can interpret its performance clearly.

Allow unlabeled history to advance through all periods. Only mature labels may enter predefined fraud-history features. Use strict timestamp comparisons for prediction history to remove ambiguity around simultaneous events.

## Evidence

Training, validation, and test contain 702, 710, and 375 fraud labels, respectively. Each contains both classes. Every record is assigned once. Boundary and history tests pass. Repeated split generation produces identical files. The protocol fixes the original dataset hash so data cannot silently change underneath an experiment.

## Limitations

Seven days is an assumption, not a measured industry delay. One eight-day synthetic test period cannot establish robust real-world performance. Fitting preprocessing and constructing historical features still need implementation and verification in later stages.

## Interview explanation

"I kept earlier transactions for training and later ones for evaluation because the service would predict future payments. I assumed labels arrive seven days later, excluded immature labels from fitting, and waited for validation labels before selecting a model. I also checked that transaction history cannot include the current or future transaction."
