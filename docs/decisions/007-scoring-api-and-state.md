# Decision 007: Serve the frozen policy with explicit outcomes and durable events

## Problem

The offline simulator already contains outcomes. A scoring request must not require or expose the current payment's outcome to the model. A service also needs clear behavior for retries, chronological history, and restart recovery, while preserving policy v1's completed assessment.

## Alternatives

- Accept a caller-built feature vector: simpler, but moves the hardest time-safety guarantees outside the service.
- Keep only in-memory state: easy to demonstrate, but a restart loses history and duplicate-request knowledge.
- Add a distributed queue, cache, and database: more operational complexity than this local prototype needs.
- Calculate features locally and keep an ordered SQLite event log with cached responses: understandable and verifiable for a single-process prototype.

## Choice and reason

Choose the final option. FastAPI exposes `/score` for one complete timestamp group and `/labels` for explicit outcome events. Scoring rejects labels and unknown fields. Validate IDs, finite nonnegative amounts, and timezone-free timestamps before changing state. Keep the simulation's seven-day outcome delay exactly; reject earlier/later or retroactive outcome events rather than silently changing frozen history semantics.

Use the unchanged frozen `HistoryState` calculations. Its simulator interface automatically schedules the supplied outcome; the serving adapter removes these placeholder queue entries immediately. Actual known outcomes are inserted only through the outcome endpoint. Unknown outcomes remain absent from terminal-label counts, rather than becoming assumed genuine. Tests compare every served feature with independent/offline semantics across more than 21 simulated days.

One request must contain all payments sharing its timestamp. The service scores every member using earlier history, then updates state. Later separate requests at the same timestamp and requests moving behind the global event-time watermark are rejected. Labels arriving exactly at a decision timestamp remain excluded until a later decision. The caller is responsible for grouping simultaneous events completely.

## Durability and retries

Use a per-process lock around state transitions and an OS file lock to prevent a second service owner opening the same database. Run one Uvicorn worker. SQLite stores the policy fingerprint, ordered validated events, and original responses, with WAL journaling and synchronous FULL commits.

Compute a proposed history state on a copy, score the model, then commit the event/response in one database transaction. Adopt the proposed in-memory state only after a successful commit. Prediction or write failures leave the prior memory state intact. On startup, reconstruct events in order and require reproduced responses to match saved responses before accepting traffic.

`request_id` is scoped to the endpoint. An identical retry returns the original decision and features without advancing history; a changed body under an existing key returns conflict. Retries may arrive after simulated time has advanced because cached requests are checked first. Distinct requests reusing an existing transaction ID are rejected. Outcome corrections are rejected under this version.

## Dashboard and replay

Serve a small dashboard from the local API, showing scored/approved/reviewed totals, pending or reported outcomes, and recent scores. Users can submit a payment or report an eligible outcome. The interface labels decisions as simulated and scores as uncalibrated, and displays the preserved final-assessment result rather than a new accuracy claim.

Use a seeded, separately generated demonstration fixture for replay. Interleave payments and explicit label arrivals through actual HTTP. Compare the resulting feature vectors and scores with offline calculations on that fixture. This verifies serving consistency; it does not create a new fraud-performance estimate or rerun the observed final test.

Keep `requirements.txt` unchanged because it is frozen into policy v1. Pin added API dependencies in `requirements-api.txt`, which includes the original file. No model, threshold, feature implementation, or final result is changed.

## Measurement and limitations

Measure client scoring requests over loopback through receipt of the complete response body, with one long-lived HTTP connection. This includes serialization, validation, history snapshots/calculation, prediction, SQLite commit, and response transfer, but excludes client JSON decoding. Separately report the server service-call timer, which excludes request parsing and response serialization. Neither is interchangeable with Stage 5's model-only benchmark.

The prototype is serialized, bound to loopback, and intended for local synthetic demonstrations. State copies, permanent duplicate-ID knowledge, response storage, and startup replay grow with event history; high-volume scaling is not established. There is no multi-worker distributed state, authentication, event-time correction/reordering, arbitrary label-delay support, production monitoring, or payment-network integration. The seven-day arrival and complete-label assumptions remain simplifications. No throughput or latency deadline was supplied or claimed met.

Results, commands, test coverage, and measured request timings are recorded in [the API guide](../scoring-api.md). Browser automation was unavailable in this session; dashboard markup, JavaScript syntax, HTTP delivery, and backing endpoints are checked, but a visual browser inspection is not claimed.

## Interview explanation

"I served the frozen model through an API that builds its own time-safe features. Outcomes arrive through a separate delayed-label endpoint. I used a durable event log and request keys so retries do not count payments twice and restarts recover history, then compared served scores with offline replay. I measured full scoring requests separately because feature and storage work make them slower than model inference alone."

## References

- [FastAPI model loading with lifespan](https://fastapi.tiangolo.com/advanced/events/).
- [FastAPI endpoint testing](https://fastapi.tiangolo.com/tutorial/testing/).
- [Pydantic strict validation](https://docs.pydantic.dev/latest/concepts/strict_mode/).
- [Python SQLite transaction control](https://docs.python.org/3.13/library/sqlite3.html#transaction-control).
