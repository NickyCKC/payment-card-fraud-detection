# Stage 7: Local scoring API and replay demonstration

Implemented on October 17, 2026. The service uses frozen policy v1 without retraining, changing its threshold, or repeating the completed final assessment.

## Start and use

From the repository in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
$env:FRAUD_DB_PATH = 'data/service/state.sqlite'
.\.venv\Scripts\python.exe -m uvicorn service.api:app --host 127.0.0.1 --port 8765 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8765/` for the dashboard or `http://127.0.0.1:8765/docs` for interactive API documentation. Stop a foreground server with Ctrl+C before starting another on the same port. Restarting with the same database restores history and cached responses; choosing a new database path starts an empty demonstration.

The demonstration started in this session uses `data/service/demo-measured.sqlite` on port 8765 and contains the completed replay. The default `state.sqlite` path above is a separate database for later use. SQLite databases, journals, lock files, and generated replay artifacts stay under ignored `data/` or `reports/` directories.

The dashboard shows payment/review/approval/outcome totals and recent decisions. Submit a payment at a later simulated timestamp or report an eligible outcome. Reporting an outcome advances the simulated clock by seven days; the selector lists eligible recent outcomes in arrival order. Outcomes whose arrival time is already behind the clock cannot be submitted under this protocol.

## API contract

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Ready status after successful policy verification and recovery |
| `GET /status` | Counts, current event time, and policy fingerprint |
| `GET /recent` | Recent accepted decisions and any reported outcome |
| `POST /score` | Score one complete group of 1-256 simultaneous payments |
| `POST /labels` | Report 1-256 known outcomes at their fixed arrival timestamp |

Example scoring body:

```json
{
  "request_id": "manual-1",
  "transactions": [{
    "transaction_id": 1,
    "timestamp": "2026-05-01T12:00:00",
    "customer_id": 0,
    "terminal_id": 0,
    "amount": 50.0
  }]
}
```

The response includes a score, simulated `approve`/`review` decision, calculated feature values, threshold, policy version/fingerprint, retry indicator, and server processing time. The score is uncalibrated. Feature values are diagnostics, not causal explanations of individual predictions.

Example outcome body for that payment:

```json
{
  "request_id": "label-1",
  "observed_at": "2026-05-08T12:00:00",
  "outcomes": [{"transaction_id": 1, "is_fraud": 0}]
}
```

IDs must be nonnegative integers; amounts must be finite nonnegative numbers; timestamps must be timezone-free ISO calendar strings within the supported nanosecond range. Extra fields, numeric strings in strict numeric fields, and outcomes supplied in a scoring request are rejected with HTTP 422. Scoring never accepts precomputed caller feature vectors or a current fraud label.

### Time and history rules

- Every transaction in a scoring request shares one timestamp. The caller must include all simultaneous payments together; a later separate group at the same time is rejected.
- New payments advance strictly beyond the last scored group and cannot move behind the global event-time watermark.
- Outcome arrival must equal the accepted payment timestamp plus seven days and cannot move behind the watermark. Early, late, retroactive, unknown-ID, and conflicting outcomes are rejected under policy v1.
- Labels arriving exactly at a payment timestamp are excluded from its history and enter only at a later decision.
- Unknown outcomes stay unknown; they do not enter the genuine-label denominator automatically.
- A first-time customer/terminal uses the existing frozen missing-history defaults and flags.

### Retries, errors, and recovery

An identical body with the same endpoint/request ID returns the original decision/features with `replayed: true`. It does not update history again, even if simulated time has advanced. Reusing the key with different content, reusing a transaction ID under another scoring request, or violating time order returns HTTP 409. A storage write failure returns HTTP 503 and can be retried using the original request ID.

Events and responses are committed atomically in SQLite before proposed in-memory state is adopted. Prediction failures and tested write failures preserve prior history. An exclusive OS file lock prevents two service owners using one database. Startup verifies the frozen artifacts, loads the model, replays the durable event sequence, and compares reproduced responses with the originals. A policy/database mismatch or inconsistent recovered event fails startup.

The service uses one Uvicorn worker and serializes state changes. It is not a distributed serving system. Copying history to stage updates, permanent duplicate-ID tracking, cached responses, and startup replay have costs that grow with history. They prioritize understandable rollback/recovery for this measured local prototype; high-volume behavior has not been established.

## Replay a separate demonstration fixture

Start with an empty database, then run in a second PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_replay --url http://127.0.0.1:8765 --groups 240
```

The replay refuses a database that already contains payments. Choose a new database path and restart to run another independent demo. It generates its own April 2026 fixture with seed 71; it does not read the project's final-test CSV or call its evaluator.

The fixed fixture contains 240 timestamp groups, 252 payments, and 194 outcome reports delivered before its final event time. Every twentieth group has two simultaneous payments. The resulting decisions were 28 reviews and 224 approvals. These are demonstration counts, not a fraud accuracy estimate; the fixture's arbitrary outcomes are used to test event/history semantics.

The command compares all HTTP-returned feature vectors and scores with frozen offline calculations on the same fixture. Feature values matched within 1e-10 and scores were identical. Two separate HTTP runs also produced identical stored predictions, with summary fingerprint `b10f4438d310cf1f1cf38ec8a6695b056cfb09b0ab9101db1145d923d2d4358f`.

## Full scoring-request latency

Both runs used one long-lived HTTP connection over loopback to one worker. The first 20 score calls are excluded as warm-up, leaving 220 measured calls per run, with one or two payments per call. Outcome-report requests are not included in this scoring latency summary.

| Timer | First run p50 / p95 | Second run p50 / p95 |
| --- | ---: | ---: |
| Client score request, milliseconds | 19.45 / 109.15 | 20.47 / 115.42 |
| Server service-call processing, milliseconds | 17.30 / 99.90 | 18.11 / 105.37 |

Client timing includes JSON request serialization, HTTP transfer, routing/validation, feature snapshots/history calculations, prediction, SQLite durable commit, and complete response-body receipt. It excludes client JSON decoding. The service timer starts inside the service method and excludes HTTP parsing/Pydantic validation and response serialization/transfer.

These timings are substantially higher than the earlier model-only p95 of about 0.63 ms. They cover different work; this experiment does not attribute the extra time to a specific component because no component-level profiling was performed. There was no concurrent load, throughput benchmark, or specified service latency deadline.

Hardware: Windows 11, Intel64 Family 6 Model 154 Stepping 3, 20 logical CPUs available. Prediction computation is limited to one thread. API versions and detailed results are in `docs/api-demo-results.json`; model/data versions remain the frozen versions. Shared-machine scheduling and storage activity affect results.

## Checks and limitations

All 63 tests pass. Service checks cover offline/API feature and score equality across more than 21 simulated days, exact label-arrival boundaries, unknown outcomes, strict input handling, same-time/out-of-order rejection, identical/conflicting retries, concurrent duplicate requests, prediction failures, actual SQLite rollback, 503 recovery, restart recovery including pending labels, exclusive database ownership, and dashboard/recent-decision HTTP responses.

Dashboard JavaScript syntax passes Node's syntax check. Browser automation was unavailable, so visual layout and interactive browser behavior were not visually inspected. The backing endpoints and HTTP-served page were checked.

Dependencies are pinned separately in `requirements-api.txt`; frozen `requirements.txt`, policy/model/feature code, and final-assessment artifacts remain unchanged. No new model tuning or final-test evaluation occurred.

The API is bound to loopback and has no authentication or production deployment configuration. Label arrival is fixed, late corrections are unsupported, and state handling is designed for a single process. The existing final false-positive result remains **1.18%**, above the validation target. No real payment integration, production readiness, throughput guarantee, or new accuracy claim is made.

See [decision 007](decisions/007-scoring-api-and-state.md) for alternatives and interview reasoning. Stage 8 will consolidate clean setup, architecture, reproducibility, and remaining limitations.
