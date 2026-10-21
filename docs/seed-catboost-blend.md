# Fixed seed-aggregated forest and CatBoost blends

Status: all fifteen validation thresholds and three candidate selections frozen; one-time later replay and independent reconciliation complete. See [Decision 037](decisions/037-aggregate-forest-seeds-before-catboost-blending.md).

Across the identical 251 frauds and 170,635 genuine payments:

| Recipe | Fraud caught | Missed fraud | False alarms | Actual FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest reference | 208 | 43 | 101 | 0.05919% | 0 |
| Single seed-42 blend | 209 | 42 | 103 | 0.06036% | 0 |
| Minimum forest score, then blend | 209 | 42 | 115 | 0.06740% | 0 |
| Median forest score, then blend | 209 | 42 | 125 | 0.07326% | 0 |
| Mean forest score, then blend | 209 | 42 | 120 | 0.07033% | 0 |
| Validation-selected recipe | 209 | 42 | 107 | 0.06271% | 0 |

Reject the three new aggregates as improvements over the single seed-42 blend: none adds fraud capture and all add false alarms. The validation-selected recipe uses minimum in Period 1 and the forest-only control in Periods 2 and 3. It catches one more fraud than the forest reference but adds six false alarms, so it does not achieve joint improvement either.

| Period (frauds / genuine) | Forest: caught / false alarms | Single blend | Minimum | Median | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 104 / 51 | 104 / 54 | 104 / 55 | 104 / 56 |
| 2 (57 / 56,906) | 44 / 20 | 44 / 18 | 44 / 15 | 44 / 18 | 44 / 16 |
| 3 (75 / 56,887) | 61 / 33 | 61 / 34 | 61 / 46 | 61 / 52 | 61 / 48 |

Taking a minimum does not guarantee fewer alerts when the new recipe receives its own validation-calibrated threshold. A lower threshold can offset lower scores. This experiment aggregates raw scores before thresholding; it does not test voting over independently calibrated member decisions. That is a distinct, unimplemented hypothesis and must freeze its own validation cutoffs before replay.

The [reviewed results](seed-catboost-blend-results.json) check 24 source vectors, reconstruct all 15 saved combined evaluation vectors and independently check 30 operating points. Original controls reproduce 208 / 101 and 209 / 103. All 192 local tests pass. The comparison remains development evidence on repeatedly explored data; no independent final assessment or production effect is claimed.

Combine the existing forests at seeds 42, 7 and 19 using their minimum, median or mean score per payment. Weight that score at 75% and CatBoost at 25%. Include the original forest and its single-seed blend as controls. Validation selects each threshold under the 0.1% false-positive ceiling and chooses a candidate by capture, fewer false alarms and fixed order. Freeze every choice before later replay.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.blend_seed_catboost freeze
.\.venv\Scripts\python.exe -m scripts.blend_seed_catboost evaluate
.\.venv\Scripts\python.exe -m scripts.blend_seed_catboost report
```

Successful stages freeze all fifteen thresholds and three candidate selections, complete the one-time replay and print independent reconciliation counts. Do not repeat evaluation after its marker. Source data/models/scores, the service and the retained candidate remain unchanged. No new classifier fit or base-model prediction is required. Previously observed development periods and zero simulated label delay remain explicit.
