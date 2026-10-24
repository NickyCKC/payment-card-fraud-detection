# Architecture

The system has an offline experiment path and an online scoring path. Both use the same frozen history calculations and decision policy.

```mermaid
flowchart TD
    A[Pinned synthetic simulator] --> B[Validated transactions]
    B --> C[Chronological partitions and delayed labels]
    C --> D[Time-safe feature replay]
    D --> E[Train-only model fitting]
    E --> F[Validation comparisons and threshold selection]
    F --> G[Frozen policy v1 and model fingerprint]
    G --> H[One-time final assessment: completed]
    G --> I[FastAPI scoring service]
    J[Payment timestamp group] --> I
    K[Explicit seven-day outcome event] --> I
    I --> L[Proposed history state and features]
    L --> M[Fixed model score and approve/review decision]
    M --> N[SQLite event and response commit]
    N --> O[Adopt proposed in-memory state]
    N --> P[Dashboard and API response]
    N --> Q[Startup event replay and response verification]
    Q --> I
```

## Offline boundaries

`scripts/prepare_data.py` generates and validates synthetic records. `prepare_splits.py` applies fixed dates and label eligibility. Feature code reads earlier observations and only mature labels. All simultaneous payments are calculated before their group updates history.

Experiment scripts fit eligible training rows and use validation outcomes for selection. `freeze_policy.py` preserves the existing selected model and threshold, with fingerprints and versions. The final evaluator was run after the freeze commit; its result is now historical evidence and is not part of routine startup or regression checks.

## Serving boundaries

`service/schemas.py` validates payment and outcome inputs separately. `service/engine.py` stages a copy of the history state, calculates features using unchanged frozen code, and predicts with the original model. Unknown outcomes are not counted as genuine.

`service/store.py` commits an accepted event and its original response in SQLite before the engine adopts proposed state. A duplicate endpoint/request ID returns its cached response. A changed request under that key is a conflict. A process file lock and an in-process lock enforce the single-owner, serialized-state design.

Startup restores accepted events in order and requires reproduced responses to match stored responses. An interrupted process after commit can recover the committed event on restart. The dashboard uses the same API and does not contain model logic.

## Artifact boundaries

| In Git | Local, ignored |
| --- | --- |
| Source, tests, pinned requirements, policy/configurations | Frozen model binary |
| Source attribution and license | Generated transaction CSVs and split files |
| Reviewed metrics and decision explanations | Row-level predictions and error examples |
| Original final-assessment summary | Service databases, event logs, and locks |
| Architecture and reproducibility guides | Frozen-artifact ZIP backups and clean-check environments |

The artifact bundle restores four allowlisted files: model, split manifest, final-assessment completion marker, and original final results. It does not back up service state or transactions. Checksums bind it to the committed policy and completed result.

## Current limits

The model is an in-memory CPU estimator, state changes are serialized, and history staging copies state. There is no distributed feature store, concurrent-worker coordination, arbitrary event reordering, or production deployment. Label timing is exactly seven days. See [the model card](model-card.md) and [service guide](scoring-api.md).

The diagram is a code-native architecture view. Browser automation was unavailable for a dashboard screenshot; no rendered screenshot or visual QA is claimed. The page was checked over HTTP, its JavaScript parsed, and its backing endpoints tested.

## Retained original-card ensemble profile

The additional [ensemble application](ensemble-serving.md) consumes the original anonymized features rather than synthetic customer/terminal records. Its input representation is already transformed; the original PCA transformation from raw card details is unavailable. No delayed-label histories or synthetic label endpoint are used in this profile. The old profile and its frozen policy remain unchanged.

```mermaid
flowchart LR
    UI[Ensemble dashboard] --> API[Strict feature API]
    API --> Cache{Saved request ID?}
    Cache -->|Identical retry| Saved[Return saved result]
    Cache -->|New request| RF[Forests: seeds 42, 7, 19]
    Cache -->|New request| Cat[Shared CatBoost]
    RF --> Blend[Three fixed 75/25 member scores]
    Cat --> Blend
    Blend --> Cut[Independent frozen member cutoffs]
    Cut --> Vote[Review only with all three votes]
    Vote --> DB[Commit request and response to SQLite]
    DB --> Result[Return member explanations and decision]
    DB --> Restore[Reproduce stored responses on restart]
```

One process owns a profile-specific database, and a lock serializes inference/cache/commit. Failed inference or storage creates no successful response event; a changed payload under an existing request ID is rejected. A new server process restored 100 payments and returned a cached identical retry without duplication in the real HTTP benchmark. Combined HTTP p50/p95 were 151.78/187.12 ms under the recorded local conditions, including durable writes. See [benchmark evidence](ensemble-serving-benchmark-results.json) for exclusions and startup/recovery costs.
