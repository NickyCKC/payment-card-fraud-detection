# Remaining application milestones

Delivery scope: finish the current application and update GitHub, with the independent-data limitation documented rather than starting a separate dataset/model study. Packaging, application integration, local speed/reliability checks and demonstration documentation are implemented. No fresh accuracy assessment is claimed because no compatible unseen dataset was established from the checked public sources. This documented limitation was accepted for current project delivery on October 24, 2026.

| Milestone | State | Evidence |
| --- | --- | --- |
| Package the winning ensemble | Complete | Frozen [manifest](../configs/ensemble_candidate.json), native CatBoost export, checksum/version/input guards, [exact score/vote retention](ensemble-retention-results.json), trusted bundle restoration and isolated CLI [proof](ensemble-restoration-results.json) |
| Connect API and dashboard | Implemented and functionally checked | Ensemble application profile, strict feature schema, member explanations, durable ledger, actual HTTP example/status/recent flow; [guide](ensemble-serving.md) |
| Measure speed and reliability | Complete for the documented local conditions | [90-request HTTP benchmark](ensemble-serving-benchmark-results.json), changed process identity on restart, 100 restored payments, identical retry without duplication, offline/API, concurrency and failure-injection tests |
| Independent data requirement | Accepted delivery limitation; actual assessment not performed | Original Kaggle download matches explored data exactly; four alternatives reviewed without established compatibility; [availability evidence](fresh-data-availability-results.json) and [guarded assessment workflow](fresh-data-availability.md) |
| Finish demonstration/documentation | Implemented; live visual QA unavailable | Artificial request example, CLI/API/dashboard setup, architecture and reproducibility instructions; [HTML/JS/HTTP checks](ensemble-dashboard-checks.json); no screenshot claimed because no browser is connected |
| Update GitHub | Verified implementation and evidence pushed; verification follow-up recorded at delivery | Keep data/models/raw reports outside Git and preserve repository privacy |

All 211 local tests pass. Portable mode excludes both service integration suites, which require retained runtime artifacts. The original synthetic policy and earlier single-forest candidate remain unchanged; the ensemble retains the latest four-model artifact rather than attributing pooled three-refit metrics to one deployment.

The [clean committed-source/runtime record](ensemble-clean-runtime-results.json) separately passes 17 serving-specific tests with only declared serving dependencies and a restored bundle. Original data/synthetic weights and experiment-only libraries are absent. See the [delivery audit](ensemble-delivery-audit.md) for the final requirement-to-evidence mapping.

The complete earlier experiment goal remains recorded in [the joint-improvement audit](joint-improvement-completion.md). An implementation-ready independent assessment is not the same as actually obtaining and evaluating suitable unseen data. Independent validation remains future work; finishing the current release with that limitation does not turn old-data replay into fresh evidence.
