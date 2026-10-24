# Retained ensemble application

The unanimous original-card ensemble is packaged and connected to a local FastAPI application and dashboard. It uses the unchanged third-window forests at seeds 42, 7 and 19, a shared CatBoost classifier and three independently selected validation cutoffs. Each member combines 75% forest and 25% CatBoost scores; review requires all three alerts. The original synthetic policy and the earlier single-forest candidate remain unchanged.

## Start the application

Use Windows PowerShell from the repository root with Python 3.13.14 and the retained local artifacts:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt -r requirements-ensemble.txt
$env:FRAUD_MODEL = 'ensemble'
$env:FRAUD_ENSEMBLE_DB_PATH = 'data/service/ensemble.sqlite'
.\.venv\Scripts\python.exe -m uvicorn service.api:app --host 127.0.0.1 --port 8766 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8766/` for the dashboard or `/docs` for the API. The alternative entry point `service.ensemble_api:app` starts the same ensemble application without a profile variable. Stop the foreground server with Ctrl+C. A restart with the same database restores requests and reproduces saved results before accepting new requests.

The default `service.api:app` profile remains synthetic when FRAUD_MODEL is unset or explicitly `synthetic`. Its customer/terminal/history input contract is different. Do not send raw synthetic transaction records to the ensemble, or invent a conversion to V1 through V28. Each profile has its own database and policy binding.

## Try a request

The dashboard's Load example button supplies artificial anonymized values. It is a functional demonstration, not a fraud-accuracy example. Paste one compatible feature object and submit; the result shows member scores, exact cutoffs, alerts and the total vote count. Inputs must contain exactly Time, V1 through V28 and Amount as finite numbers; Time and Amount must be nonnegative. Scores are uncalibrated ranking values, and votes are counts rather than probabilities.

```powershell
$request = Get-Content examples/ensemble_request.json -Raw
Invoke-RestMethod -Uri http://127.0.0.1:8766/score -Method Post -ContentType application/json -Body $request
Invoke-RestMethod -Uri http://127.0.0.1:8766/status
```

Successful scoring returns three member scores and alerts, a vote count from zero to three, a simulated approve/review decision, `replayed` and server processing time. Repeating the identical request returns the saved result with `replayed: true`; changing its payload while reusing request_id returns 409. Use a new ID for a genuinely new submission. An API request accepts 1 to 128 payments; the dashboard submits one at a time. Missing/extra fields, labels, booleans, invalid numbers and malformed envelopes are rejected with 422.

For both decision paths, use [the approve example](../examples/ensemble_request.json) and [the review example](../examples/ensemble_review_request.json). Both contain artificial feature values, not labelled real payments. The retained model returns zero and three alerts respectively; this verifies functional behavior rather than detection accuracy. Submit either request with the PowerShell command above, or paste its payment object into the dashboard.

| Endpoint | Purpose |
| --- | --- |
| GET / | Ensemble dashboard |
| GET /health | Readiness, profile, policy and process identity |
| GET /status | Durable request/payment and decision totals |
| GET /recent | Recent decisions with request IDs, amount and dataset-relative time |
| GET /example | Clearly artificial feature example |
| POST /score | Strict anonymized inputs, unanimous decisions and idempotent request handling |

The service serializes requests and commits results to SQLite only after inference succeeds. Storage or prediction failures return 503 without adding a successful event; retry with the same request_id. The database is tied to the manifest hash and has one process owner. Invalid stored responses cause startup verification to fail. This is a local single-process prototype, without distributed workers, production load guarantees or raw-payment feature generation.

## Package and restore

The frozen manifest is [ensemble_candidate.json](../configs/ensemble_candidate.json). Local weights and the ZIP bundle are ignored by Git. The bundle lives at `models/exports/ensemble-candidate-v1.zip`; a fresh checkout needs this trusted local artifact separately from the source code. It includes the four models, scorer, feature transformer, input checks, pinned runtime requirements and license/attribution files. CatBoost uses a native binary, so prediction does not import the earlier experiment wrapper or its sampling/LightGBM/XGBoost machinery.

After installing requirements, restore the trusted bundle into a checkout with matching code:

```powershell
.\.venv\Scripts\python.exe -m scripts.restore_ensemble_bundle --bundle models/exports/ensemble-candidate-v1.zip
.\.venv\Scripts\python.exe -m scripts.ensemble_candidate --input examples/original_card_payment.json
.\.venv\Scripts\python.exe -m scripts.verify_ensemble_bundle
```

The restore command checks the trusted archive hash, exact member list, safe paths and file hashes, and refuses to replace different existing files. Successful verification restores into an isolated temporary directory, runs the scorer in a fresh process and confirms identical scores/votes/decisions and refusal to overwrite a conflict. The bundle intentionally contains a scorer rather than the web application; API/dashboard source is supplied by the checkout. See [retention](ensemble-retention-results.json) and [restoration](ensemble-restoration-results.json) evidence.

`scripts.prepare_ensemble_candidate` reproduces retention from the original ignored experiment checkpoints and verifies all 28,481 validation and 56,962 evaluation rows. It performs no retraining. Existing different artifacts must be explicitly versioned rather than overwritten.

## Measured results and limits

The retained four-model artifact reproduces all four saved model score vectors and every vote exactly. Its own already observed evaluation result is **61/75 frauds caught, 33/56,887 genuine payments flagged**. The earlier **209/251 captures and 98/170,635 false alarms** belong to a recipe with three separate chronological refits, not this single serving artifact. Neither is independent fresh validation.

The [real HTTP benchmark](ensemble-serving-benchmark-results.json) uses 90 fresh single-payment requests in three rounds, after ten warmups, on local Windows with one worker, one forest job and one numerical/CatBoost thread. Requests reuse an HTTP connection and include JSON handling, scoring and durable SQLite writes.

| Measurement | p50 | p95 |
| --- | ---: | ---: |
| Validated scorer call, without HTTP/SQLite | 146.97 ms | 179.22 ms |
| Full loopback HTTP request | 151.78 ms | 187.12 ms |
| Server-reported processing | 146.51 ms | 183.44 ms |

Model loading is excluded from those per-call timings. Initial startup measured 7.95 seconds; restart plus reproduction of 100 saved responses measured 20.59 seconds. The process identity changed, all 90 measured responses matched offline scoring, totals restored and an identical retry after restart produced no duplicate. Startup replay scales with stored history and is not a constant-time recovery design. No remote network, TLS, concurrent-load throughput or production latency guarantee is included.

The integration suite covers offline/API equality, strict inputs, cache/conflict behavior, restart, concurrent duplicate requests, corrupt saved responses and injected inference/storage failures. All 211 local tests pass. The served HTML, JavaScript syntax, duplicate DOM IDs and real HTTP example/status/recent flow were checked. No browser was connected to the UI tool, so **live visual QA and a screenshot are not claimed**; see [dashboard evidence](ensemble-dashboard-checks.json).

The [clean runtime check](ensemble-clean-runtime-results.json) extracted the committed source tree without datasets or model artifacts, created a new virtual environment and installed only requirements-api.txt plus requirements-ensemble.txt. The bundle restored, all 17 serving-specific tests passed and an isolated CLI/API check reproduced approve/review examples and cached retries. The original dataset and synthetic policy model were absent, as were imbalanced-learn, LightGBM and XGBoost. This is clean-runtime functional evidence, not fresh fraud-detection evidence. The bundle ZIP itself must be supplied separately at the documented location before running its verifier.

## Independent validation

Fresh-data assessment remains pending. A fresh download from the original Kaggle source is byte-identical to the explored CSV, and the checked alternatives do not establish compatible PCA/Time inputs. The executable assessment guard and provenance template are ready, but no new independent accuracy result is reported. See [source availability](fresh-data-availability.md) and [implementation progress](ensemble-implementation-progress.md).
