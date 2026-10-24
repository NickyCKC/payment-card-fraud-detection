# Decision 040: Serve a distinct original-card profile

The existing synthetic API accepts customer/terminal transactions and maintains delayed-label histories. The original-card ensemble accepts Time, V1 through V28 and Amount from a confidential anonymized representation. These inputs cannot be converted from the synthetic transaction form, and the original frozen policy must remain reproducible.

Add an ensemble application profile selected with FRAUD_MODEL=ensemble, also available directly as service.ensemble_api:app. Keep the original profile as the default. Use separate databases, strict feature validation, one local worker, a version-bound SQLite ledger and request-id idempotence. Predict before committing a response; failed inference or storage must not create a successful result. Serialize concurrent requests, cache identical retries and reject conflicting reuse of a request ID. On restart, reproduce stored outputs using the immutable model before accepting new requests.

Expose member scores, their own cutoffs, member alerts, total votes and the simulated decision. Votes are counts rather than probabilities; no average score is invented as an explanation of unanimity. The dashboard accepts the actual anonymized input contract, includes a clearly artificial example and displays historical single-artifact evaluation separately from new submissions. The ensemble profile has no synthetic customer histories or simulated label-delay endpoint.

Test offline/API equality, strict inputs, persistence, restart consistency, concurrency and injected failures. Measure validated scorer calls and actual loopback HTTP requests including durable writes. Verify server process identity changes during restart; Windows venv launchers require stopping the full child process tree in the benchmark harness. Combined request latency is a local measurement, not a production throughput guarantee.

See the [serving guide](../ensemble-serving.md) and [benchmark evidence](../ensemble-serving-benchmark-results.json).
