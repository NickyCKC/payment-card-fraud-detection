# Daily-phase forest seed stability

Status: six new fits, individual/mean validation freezes, later evaluation, independent reconciliation, and case-overlap diagnosis complete. See [Decision 027](decisions/027-check-forest-randomness-and-fixed-seed-mean.md), [reviewed aggregate results](forest-seed-stability-results.json), and [overlap results](forest-seed-overlap-results.json).

The fixed recipes use the same 300 trees per forest, daily-relative-phase inputs, balanced class weights, minimum leaf size 5, and chronological windows. Only random_state differs. The equal-weight mean averages the three member scores without learned weights. Later periods contain 251 frauds and 170,635 genuine payments, with zero simulated label delay.

| Recipe | Fraud caught | Missed fraud | False alarms | Pooled FPR | Recall | Precision | F1 | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 42, reference | 208 | 43 | 101 | 0.05919% | 82.87% | 67.31% | 0.7429 | 0 |
| Seed 7 | 208 | 43 | 132 | 0.07736% | 82.87% | 61.18% | 0.7039 | 0 |
| Seed 19 | 208 | 43 | 123 | 0.07208% | 82.87% | 62.84% | 0.7148 | 0 |
| Fixed three-seed mean | 208 | 43 | 118 | 0.06915% | 82.87% | 63.80% | 0.7210 | 0 |

Every recipe catches 103/119, 44/57, and 61/75 frauds in Periods 1?3. The independent overlap check confirms these are **exactly the same fraud cases**, not merely equal counts. All four catch the same 208 and miss the same 43. This supports capture stability across these three predetermined seeds on these rows; it does not establish stability under new transaction distributions.

| Period (genuine payments) | Seed 42 false alarms | Seed 7 | Seed 19 | Fixed mean |
| --- | ---: | ---: | ---: | ---: |
| 1 (56,842) | 48 | 56 | 48 | 50 |
| 2 (56,906) | 20 | 22 | 19 | 19 |
| 3 (56,887) | 33 | 54 | 56 | 49 |

All individual period FPRs remain below 0.1%, but some are close: seed 7 reaches 0.09852% in Period 1 and seed 19 reaches 0.09844% in Period 3. Empirical compliance is not a guarantee for future periods. The original reference has fewer pooled false alarms than either additional seed or their fixed mean.

Across the four policies, 95 genuine payments are flagged by all and 140 by at least one. Those intersection/union counts are **diagnostics, not eligible consensus policies**; their combining rules were not frozen as operating candidates before this evaluation. They do not justify reporting a new independently validated gain.

## Recommendation from this comparison

Retain the seed-42 daily-phase forest. The mean catches no additional fraud, adds 17 false alarms, and would require three models (900 trees) when evaluated directly. No serving-latency measurement is claimed for the mean. Do not select a new seed based on evaluation outcomes. This comparison does not prove a globally optimal seed or learner.

Next consolidate the completed candidate evidence, document why the selected recipe fits the user's recall-under-0.1% criterion, and retain a reproducible separately saved candidate with its actual threshold and input requirements. Keep the original synthetic service and consumed final results preserved. Longer-period independent validation remains needed for broader generalization claims; the original card data has already been repeatedly explored.

## Commands and verification

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_seed_stability fit
.\.venv\Scripts\python.exe -m scripts.run_forest_seed_stability evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_seed_stability report
.\.venv\Scripts\python.exe -m scripts.audit_seed_overlap
```

Fit completed all six individual models before freezing three mean validation outcomes. The mean freeze binds the individual freeze and exact member-score hashes. Evaluation is guarded against repetition; do not rerun it after the existing marker. Report can recheck source models and results without making new predictions. Models and row-level outputs remain ignored under `reports/forest-seed-stability/`.

The report reconciled 12 new and six reference vectors, reconstructed three mean validation vectors, checked three saved mean evaluation vectors, and independently verified 204 operating points. The overlap audit fingerprint-checks all 12 later member/mean vectors, reconstructs the mean again, verifies frozen thresholds and counts, and saves only aggregate case-overlap counts. All 158 local tests pass, including checks for mean weights, unchanged model parameters, freeze tampering, and equal counts hiding different cases. No original-service change or fresh final assessment was performed.
