# Ensemble application delivery audit

Current delivery implements the retained ensemble, application integration, local benchmarks, reliability checks, examples and documentation. The accepted scope is to finish the current project with the independent-data limitation documented, rather than begin a different dataset/model study. No fresh accuracy assessment or production deployment is claimed.

| Requirement | Current evidence |
| --- | --- |
| Concrete model package | New immutable [manifest](../configs/ensemble_candidate.json), four retained models, runtime/input/hash guards, unchanged member cutoffs and trusted local archive |
| Packaging preserves existing predictions | [Retention record](ensemble-retention-results.json) reproduces four model score vectors and all votes on 28,481 validation and 56,962 already observed evaluation rows |
| Restore and score without the experiment environment | [Restoration record](ensemble-restoration-results.json) plus [clean runtime verification](ensemble-clean-runtime-results.json): safe archive checks, no overwrite of conflicting files, isolated CLI import, 17 serving-specific tests with only declared dependencies |
| API and dashboard use the ensemble | Explicit ensemble profile, strict original-feature requests, unanimous member explanations, actual HTTP approve/review examples, cached retries and served HTML/JavaScript checks |
| Persist/recover decisions correctly | Integration tests for strict inputs, offline/API equality, restart, conflicting/identical/concurrent IDs, corruption and injected failures; real new-process restart reproduces 100 saved responses without duplication |
| Measure complete ensemble request cost | [90-request real HTTP benchmark](ensemble-serving-benchmark-results.json): 151.78 ms p50 / 187.12 ms p95 with durable writes under stated local single-worker conditions |
| Preserve original artifacts and honest metric scope | Original policy and single-forest candidate verify unchanged; served artifact's 61/75 capture and 33/56,887 false alarms remain separate from pooled three-refit 209/251 and 98/170,635 |
| Resolve independent-data milestone honestly | [Five-source Kaggle review](fresh-data-availability.md) and byte-identical fresh original download; accepted data limitation documented, guarded future assessment command supplied, no fabricated independent result |
| Demonstration and setup | [Serving guide](ensemble-serving.md), approve/review artificial examples, package/restore commands, application profile instructions and architecture diagram |
| Source control and privacy | Reviewed source, configs and compact evidence committed/pushed to the existing private repository; raw data, binaries, ZIPs, databases, logs and clean runtime directories remain ignored |
| Validation | 211 local tests, 189 portable tests, 17 clean-runtime serving tests, dependency checks, artifact checks and documentation links pass; hosted CI is not claimed |

Live browser visual QA is unverified because no browser was connected. HTML syntax/structure, JavaScript parsing, served bytes and real HTTP flows were checked; no screenshot or pixel-level rendering claim is made. This does not certify production capacity, future fraud performance or probability calibration. Independent compatible observations remain future work under the accepted limitation.

The model archive remains a separate local artifact at models/exports/ensemble-candidate-v1.zip. A source-only clone needs that trusted package for serving, or the earlier reproducible experiment artifacts to regenerate it. No real payment/card details, production routing or cloud deployment were introduced.
