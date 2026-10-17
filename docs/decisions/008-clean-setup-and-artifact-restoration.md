# Decision 008: Reproduce development and restore the assessed artifact separately

## Problem

Source and pinned dependencies alone do not include the original ignored model binary. Rebuilding a candidate is not automatically proof that it is the exact artifact whose final result was recorded. A clean setup needs an honest path to both development reproduction and frozen-policy serving.

## Alternatives

- Commit generated data, models, and databases: mixes runtime artifacts with source and conflicts with the repository's artifact policy.
- Refit and overwrite policy v1 on every setup: destroys the connection to its historical assessment.
- Preserve a small, verified local bundle and restore it into a clean checkout: keeps the original artifact and assessment identity while development remains reproducible from code.

## Choice and reason

Choose the bundle. Allow exactly the frozen model, split manifest, completion marker, and original final-results record. Validate against the committed policy and final summary, reject extra/duplicate ZIP paths and changed payloads, and refuse to overwrite differing existing artifacts. Do not extract arbitrary archive paths or include transaction/service databases. Restore does not deserialize the model or run predictions; normal service startup verifies the artifact before loading it.

Verify setup using a separate local Git clone and new virtual environment with the same pinned Windows/Python versions. Restore the bundle, run all checks, regenerate synthetic data/splits, and compare fixed development outputs with committed summaries. Do not repeat the completed final assessment. Treat variable latency separately from deterministic predictions.

Add a consolidated local check command and an optional manual Windows CI workflow. Portable CI runs artifact-independent checks only; full service tests require the restored original model and manifest. Do not hide that distinction or claim a hosted run succeeded without evidence.

Keep Docker/cloud deployment optional because this verified target is local Windows, and containerization would not recover a missing historical binary. Keep screenshots as optional visual evidence: no browser surface was available, so HTTP, endpoint, and JavaScript checks do not imply visual QA. Preserve the original staged plan in a separate roadmap and make the README a concise entry point.

## Evidence

Bundle round-trip, corruption, unexpected paths, and overwrite safeguards are tested. All 67 tests pass in both the working environment and a separate clean clone/new virtual environment. Data and development-result hashes reproduce, and the clean HTTP startup/recovery check passes. See [the verification record](../reproducibility-results.json). These checks are separate from original selection/final-assessment evidence; the completed final evaluator was not invoked.

## Limitations

The original bundle must be retained outside an expendable checkout for reliable backup. Version fingerprints restrict restoration to the frozen environment. Portable CI does not cover artifact-dependent service tests. Browser screenshots, Linux/container compatibility, hosted deployment, and production scaling remain unverified. The repository stays private; older history was not rewritten as part of current documentation cleanup.

## Interview explanation

"I separated reproducible development experiments from restoration of the exact assessed model. A checksum-verified bundle restores the model and completed-assessment record into a clean environment, while automated checks verify time safety, scoring consistency, retries, and recovery. I preserved the original final outcome rather than silently retraining and reusing its test."
