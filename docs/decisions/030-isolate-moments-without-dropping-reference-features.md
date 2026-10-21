# Decision 030: Test row moments without removing existing signals

The full Hugo feature-transfer bundle caught 207/251 frauds with 122 false alarms and breached the ceiling in Period 1. That bundle also selected fewer columns, changed numeric precision and replaced the daily-phase view. Its result does not isolate the row statistics themselves.

Preserve every original daily-phase forest input and append either PCA sample standard deviation alone, or PCA mean/sample standard deviation/unbiased skew. Retain float64 input precision, raw amount, all 28 PCA values and both phase columns. No training-label selector, undersampling, scaling or log transformation is added. This is a deliberate moment-only adaptation, not a repeat of the author's float32 complete recipe. The inspiration is attributed in [the external study](../external-recipe-transfer.md).

Keep the exact reference's 300 trees, leaf size 5, balanced weights, seed 42 and sqrt feature rule. The resulting 32/34 columns both retain a nominal five split features, although adding columns changes random feature encounters and prevents claiming a pure causal effect from a small difference. Fit six fixed models on the existing chronological windows, freeze before later predictions, and preserve zero simulated delay and the 0.1% per-period ceiling.

The new objective asks for more fraud caught and fewer false alarms. The joint reference is 208/251 frauds and 101/170,635 false alarms; strict joint improvement requires greater capture and fewer false alarms, with no period breach. Partial tradeoffs must be labeled separately. The data remains repeatedly explored development evidence; neither an independent final assessment nor service promotion is implied. See the [moment experiment](../forest-moments.md).
