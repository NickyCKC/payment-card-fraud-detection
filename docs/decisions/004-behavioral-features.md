# Decision 004: Customer spending and delayed terminal history

## Problem

Amount and time of day miss most validation fraud. The same amount can be ordinary for one customer and unusual for another, and payments at a terminal can share risk. Add observable history without leaking later transactions or labels.

## Alternatives

- Feed customer and terminal IDs directly into the model: IDs are arbitrary and do not explain behavior.
- Compute whole-dataset averages: mixes future activity into earlier decisions.
- Scan every prior row for every transaction: easy to check but unnecessarily expensive for full replay.
- Maintain rolling state in chronological order: supports consistent offline and incremental calculations.

## Choice and reason

Use grouped chronological replay. Calculate all features for a timestamp before adding any of its payments to observation history. Store delayed labels in an availability queue and release only arrivals strictly before the next decision.

Customer features describe one-day and seven-day transaction counts, seven-day mean spending, current amount divided by one plus that mean, time since the previous payment capped at 168 hours, and an explicit flag for no seven-day history. The denominator's one simulator currency unit prevents division by zero. With no seven-day history, the ratio is zero and the absence flag is one.

Terminal features describe the count and fraud fraction of labels arriving in the previous 14 days, plus an absence flag. The window is based on label arrival time, not transaction time. Under the seven-day delay, it corresponds to transactions approximately 7-21 days old. Rates use both genuine and fraud labels in the denominator. A terminal without known labels gets count/rate zero and an absence flag; zero rate is not a guarantee that it is safe.

The one-day window captures recent activity, seven days provides a broader customer reference, and 14 days pools terminal labels without using all historical outcomes indefinitely. These are initial fixed choices, not optimized windows or claims about standard industry settings.

Replay all development transactions, including the pending-label pre-fit period. Only the original eligible training rows fit the scaler and model. Earlier validation transactions and mature labels may update history as validation advances, following the existing protocol. No model parameters or threshold change during replay.

Compare four feature sets with the same logistic settings: base, base plus customer history, base plus terminal history, and all features. This group-removal comparison isolates the contribution of each source of information. Select a provisional recommendation by validation recall at the existing 1% false-positive limit, then fewer false positives, then fewer features. Do not search model parameters or window sizes in this stage.

## Evidence

See [history results](../history-results.md) and the tracked JSON summary. All 39 tests pass. The optimized replay agrees with an independent history scan on boundary examples and a seeded random dataset. Timestamp-group incremental calls agree with offline replay. Future-label changes do not affect earlier features, and the pre-fit pending period contributes observations without exposing immature labels.

Two full experiment runs produce identical feature and validation-score hashes and result summaries. Each saved model is reloaded and checked for identical validation scores. Final-test rows are not read.

## Limitations

This is an in-memory replay engine for synthetic records. It queues simulated labels that already exist in the source CSV; external ingestion of label updates, durable state, concurrent requests, retries, and service integration remain future work. The queue enforces availability for features but is not a production data-access boundary.

History begins empty on the first simulation day, so early training examples lack mature label history. Sparse terminal rates can be noisy. Customer sums use floating-point arithmetic. The fixed windows and capped gap may miss longer-term patterns. Validation selection and shared transaction history mean descriptive rate intervals do not establish a significant or independent generalization improvement.

## Interview explanation

"I added customer spending history and terminal fraud history, calculating each feature before its payment was added to state. I delayed outcome information by seven days and checked the implementation against independent scans. Comparing feature groups showed that terminal history supplied most of the validation improvement, while customer history helped further at the chosen false-positive limit."
