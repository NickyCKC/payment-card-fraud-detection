# Project explanation and supported accomplishments

## Short explanation

"I built a payment-card fraud detection system that compares models on chronological synthetic data and serves a frozen decision policy through an API. The main challenge was making sure transaction history and fraud labels were genuinely available at prediction time. I also handled retries and restart recovery, and measured full request latency separately from model prediction."

## Decisions worth explaining

- **Chronological splits:** predict later payments using earlier information; avoid mixing future behavior into training.
- **Seven-day label delay:** prevent immediate use of outcomes that the operational simulation has not learned yet. This is an assumption, not an industry-standard claim.
- **Simple baselines first:** establish what amount and time alone can do before adding complexity.
- **Feature-group comparisons:** separate customer and terminal contributions. Terminal history supplied most of the initial gain.
- **Fixed model budget:** compare specific bounded configurations without an open-ended search over the same validation period.
- **Freeze before final assessment:** commit the selected model/threshold before access, preserve a target miss, and avoid test-driven tuning.
- **Explicit outcomes in serving:** unknown outcomes are never automatically counted as genuine.
- **SQLite events and request keys:** durable history and original responses support restart recovery and repeat-safe calls.
- **Separate latency scopes:** model-only timing omits the history, validation, HTTP, and storage work needed by the service.

## Measured results to describe accurately

| Evidence | Supported statement |
| --- | --- |
| Final synthetic assessment | Caught 268 of 375 frauds, 71.47% recall and 60.63% precision |
| Final genuine-payment outcomes | Flagged 174 of 14,744, a 1.18% false-positive rate; exceeded the 1% validation target |
| Feature experiment | Combined histories raised validation recall from 38.45% to 52.39% at the same 1% false-positive limit |
| Model comparison | Boosting raised validation recall to 61.41%; shallow tree offered fewer false positives and lower prediction cost |
| Model-only benchmark | About 0.63 ms single-row p95 under documented local conditions |
| Full HTTP demo | About 19-20 ms p50 and 109-115 ms p95, including state/features and durable writes |
| Serving consistency | Two 252-payment HTTP demo runs produced identical scores matching offline replay |

## Resume-ready options

Select two or three that fit the application; retain the synthetic-data qualification and relevant trade-off.

- Built a payment-card fraud detection pipeline with chronological evaluation, seven-day delayed labels, and time-safe customer/terminal features; achieved 71.47% recall and 60.63% precision on a frozen 15,119-transaction synthetic test, with a 1.18% false-positive rate.
- Compared logistic regression, decision-tree, random-forest, and gradient-boosting models under a fixed validation false-positive limit; used feature-group experiments and error analysis to explain model trade-offs.
- Developed a FastAPI scoring service with SQLite-backed event recovery, request-key deduplication, and separate outcome ingestion; verified online/offline score equality across two 252-payment HTTP replays.

## Questions to prepare for

**Why synthetic data?** The fields and generation scenarios are interpretable and reproducible. Results cannot establish real-payment quality.

**Why not call the score a probability?** We did not validate calibration. It is used for ranking and a frozen threshold.

**Why did the final false-positive rate exceed the target?** The limit was selected on validation data. Later records can produce a different rate; we preserved the observed 1.18% rather than retune on the test. We did not establish a causal reason for the shift.

**What would need to change for production?** Irregular/corrected outcomes, out-of-order events, scalable/durable feature state, authentication, monitoring, representative data and evaluation, and measured load behavior. Those are future requirements, not completed capabilities.

**What remains unknown?** Real-world performance, robust uncertainty under dependence, high-volume latency/throughput, and an operational cost-optimal policy.
