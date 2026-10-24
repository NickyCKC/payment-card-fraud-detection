# Recommended original-card solution

Application update, October 24, 2026: the later unanimous recipe now has a separately retained last-window ensemble, CLI/package restoration, API/dashboard and measured HTTP/restart behavior. See [the ensemble guide](ensemble-serving.md). The earlier single-forest artifact below is preserved. The ensemble's own last-window result is 61/75 captures and 33/56,887 false alarms; its pooled recipe result is not single-artifact accuracy. Actual fresh independent validation remains pending.

Scope update: this page records the retained candidate selected from the original 24-policy comparison. Subsequent [fixed unanimous seed-blend voting](seed-blend-votes.md) records 209/251 captures and 98/170,635 false alarms with no period breach: one more capture and three fewer false alarms than the retained forest. Its [paired completion audit](joint-improvement-completion.md) confirms the small observed development gain. Per-window validation selection yields a different result, 209 / 103. The four-model recipe is not a replacement frozen artifact or a future-performance guarantee; the original retained forest remains unchanged. Earlier claims below about the strongest measured choice apply to the original comparison scope.

The recommended measured recipe is the **daily-relative-phase, class-balanced random forest: 300 trees, minimum leaf size 5, square-root split feature coverage, seed 42**. It catches **208/251 frauds (82.87% recall)**, misses 43, and flags **101/170,635 genuine payments (0.05919% FPR)** across three chronological development periods. Every period remains below the user's 0.1% ceiling. See [Decision 028](decisions/028-retain-the-best-supported-original-card-candidate.md).

This recommendation follows the clarified objective: maximize validated fraud capture within the ceiling; 100% recall is aspirational. It is the strongest measured choice among the completed policies on this dataset, not a proof of global optimality or future-payment performance. The dataset spans two days and has been repeatedly explored. Selection uses those observed development outcomes, so it is not an independent final assessment.

## Why this recipe

The [consolidated evidence](solution-selection-results.json) reconciles 24 policies on identical rows and frozen validation thresholds. Sixteen satisfy the ceiling in all three periods; eight fail in at least one. Eligible policies are ranked by fraud caught, then fewer false alarms. Diagnostic hindsight thresholds and post-evaluation unions/intersections are excluded. Lower false alarms or higher F1 do not override the user's primary recall objective when a candidate already meets the ceiling.

The [seed check](forest-seed-stability.md) confirms that seeds 42, 7, 19 and their fixed mean catch exactly the same 208 fraud cases. The original seed has fewer false alarms than all three alternatives, so averaging adds cost without improving capture. The lower-alarm no-time forest catches one fewer fraud. The alternatives that catch 210 breach the user's ceiling and are rejected.

| Policy | Fraud caught / 251 | False alarms / 170,635 | Pooled FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: |
| Daily-phase forest, seed 42 | 208 | 101 | 0.05919% | 0 |
| Daily-phase forest, three-seed mean | 208 | 118 | 0.06915% | 0 |
| Daily-phase forest, seed 19 | 208 | 123 | 0.07208% | 0 |
| Daily-phase forest, seed 7 | 208 | 132 | 0.07736% | 0 |
| Forest without elapsed time | 207 | 89 | 0.05216% | 0 |
| Elapsed-time forest, leaf 5 | 207 | 94 | 0.05509% | 0 |
| Original weighted forest, leaf 1 | 207 | 98 | 0.05743% | 0 |
| Elapsed-time forest, leaf 20 | 207 | 106 | 0.06212% | 0 |
| SMOTE forest | 202 | 112 | 0.06564% | 0 |
| Forest-XGBoost maximum | 201 | 115 | 0.06740% | 0 |
| Conservative weighted XGBoost | 201 | 115 | 0.06740% | 0 |
| Forest-XGBoost mean | 200 | 84 | 0.04923% | 0 |
| Conservative unweighted XGBoost | 199 | 81 | 0.04747% | 0 |
| Depth-6 weighted XGBoost | 195 | 79 | 0.04630% | 0 |
| Depth-6 unweighted XGBoost | 195 | 79 | 0.04630% | 0 |
| Daily-phase forest, all split features | 179 | 117 | 0.06857% | 0 |
| Forest empirical-budget threshold | 210 | 289 | 0.16937% | 2 |
| Forest guarded threshold | 210 | 227 | 0.13303% | 2 |
| Histogram gradient boosting | 203 | 126 | 0.07384% | 1 |
| Daily-phase forest, half split features | 201 | 134 | 0.07853% | 1 |
| Scaled logistic regression | 176 | 126 | 0.07384% | 1 |
| Scaled neural network | 170 | 86 | 0.05040% | 1 |
| RBF kernel, balanced landmarks | 100 | 186 | 0.10900% | 2 |
| RBF kernel, random landmarks | 61 | 64 | 0.03751% | 1 |

## A recipe and a retained model are different

The pooled result uses **three separately trained models with their own validation-frozen thresholds**. It is not the performance of one model trained on the whole dataset.

The separately saved candidate retains the unchanged model from the third window: 199,364 training payments, followed by 28,481 validation payments. Its threshold is **0.24133462643326994**, with inclusive `score >= threshold` review semantics. On its already recorded later period it catches **61/75 frauds (81.33% recall)**, misses 14, and flags **33/56,887 genuine payments (0.05801% FPR)**. It has not been retrained on those observed evaluation rows.

The [frozen candidate manifest](../configs/original_card_candidate.json) binds the exact model binary, ordered inputs, transformer/scorer source, runtime versions, source checkpoint, and selection evidence. Its model and threshold are separate from the original synthetic service's policy v1. The [retention verification](retained-candidate-results.json) replayed all 56,962 existing third-window scores and review flags with bit-for-bit agreement; this is a consistency check, not a new accuracy assessment.

## Use the retained candidate

From the repository root with the pinned environment and retained local artifacts:

```powershell
.\.venv\Scripts\python.exe -m scripts.original_card_candidate --input examples/original_card_payment.json
```

Expected output is a JSON array with `policy`, `risk_score`, the full frozen `threshold`, and `flagged_for_review`. The included example is artificial feature data, not a real dataset row or an accuracy example. A JSON object or nonempty array of objects is accepted. Each object must contain exactly `Time`, `V1` through `V28`, and `Amount`; key order is reconstructed. Non-numeric/boolean/nonfinite values, missing or extra fields (including labels/IDs), and negative Time/Amount are rejected.

The inputs are the original dataset's anonymized PCA representation and raw amount. The 24-hour phase is relative to dataset start, not verified local clock time. The PCA conversion from new raw payment details is unavailable. Scores are uncalibrated, and review flags are simulated. This is not a live-payment deployment.

The ignored model bundle is `models/exports/original-card-candidate-v1.zip`. It contains the model, frozen manifest, scorer, transformer, pinned core requirements, and attribution/license files. It is not uploaded to Git. The [restoration check](candidate-restoration-results.json) extracted it into a checked temporary directory and used a fresh Python process to import both scorer and transformer from that restored directory. It produced the same score, threshold, and flag as the source checkout.

```powershell
.\.venv\Scripts\python.exe -m scripts.verify_candidate_bundle
```

## Measured inference conditions

The latest recorded run measured **24.18 ms p50 / 113.80 ms p95** for the retained model's pipeline. A validated scoring call, including Python feature checks and review-output construction, measured **22.69 ms p50 / 102.55 ms p95**.

The [two actual benchmark runs](candidate-benchmark-runs.json) show material tail variation: validated-call p95 was 135.45 ms initially and 102.55 ms on the retention rerun. The model and frozen threshold were unchanged; these runs do not establish a consistent latency bound.

These are local Windows single-row measurements, 300 timed calls per kind over three rounds after 20 warmups per kind, with one forest job and one numerical thread. Existing validation inputs were sampled with seed 42. The [full environment and timing record](retained-candidate-results.json) preserves the conditions. They exclude checksum/model loading, JSON parsing/serialization, HTTP/networking, history/state, and durable writes. Do not label them full-request latency or production guarantees. The measured tail is material; a tighter latency requirement would need separate optimization and validation.

## Reproduce the review

```powershell
.\.venv\Scripts\python.exe -m scripts.select_original_card_solution
.\.venv\Scripts\python.exe -m scripts.prepare_original_card_candidate
.\.venv\Scripts\python.exe -m scripts.verify_candidate_bundle
.\.venv\Scripts\python.exe -m scripts.check_project
```

The selector verifies source identities and unchanged model/checkpoint/score hashes, then recomputes 144 validation/evaluation operating points across the 24 policies, with independent confusion-matrix checks. The preparer preserves an existing matching candidate and refuses to overwrite different content. Its timing report can change across explicit benchmark reruns; its model and frozen threshold do not. Model binaries, raw data, row-level scores, and logs remain ignored. All 165 local tests pass; the original service and consumed final results verify unchanged. Hosted CI was not run.

The recommendation and separately retained candidate complete the current comparative search under the clarified criterion. **No future FPR guarantee, independent longer-period validation, production deployment, or 100% fraud capture is claimed.** More suitable independent data and a stated live-operation/latency requirement would be needed before extending this benchmark recommendation into a production decision service.
