# Fixed forest and CatBoost score blends

Status: all twelve validation thresholds and three candidate selections frozen, one-time replay complete and independently reconciled. See [Decision 033](decisions/033-test-fixed-forest-catboost-score-blends.md).

| Forest weight | Fraud caught / 251 | Missed fraud | False alarms / 170,635 | Actual FPR | Recall | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100% (reference) | 208 | 43 | 101 | 0.05919% | 82.87% | 0 |
| 25% | 209 | 42 | 127 | 0.07443% | 83.27% | 1 |
| 50% | 209 | 42 | 109 | 0.06388% | 83.27% | 1 |
| 75% | 209 | 42 | 103 | 0.06036% | 83.27% | 0 |
| Validation-selected candidate | 208 | 43 | 101 | 0.05919% | 82.87% | 0 |

The 75% forest / 25% CatBoost blend catches one additional fraud with two additional false alarms. It satisfies the ceiling in every period and is the highest-capture eligible fixed recipe measured so far, but does not improve both capture and false alarms. The 25% and 50% forest variants breach Period 1 at 0.13194% and 0.10556%, despite pooled FPR below 0.1%. A pooled average must not hide a period breach.

Validation selection chooses the forest-only control in every window. Periods 1 and 3 have exact validation capture/false-alarm ties with the 75% blend; Period 2 favors the forest by one validation false alarm. Thus the extra later capture is an observed development result, not a demonstrated gain of the validation-selected recipe. The retained candidate and service remain the forest; no blend artifact or latency advantage is claimed.

| Period (frauds / genuine) | Forest: caught / false alarms | 25% forest | 50% forest | 75% forest |
| --- | ---: | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 104 / 75 | 104 / 60 | 104 / 51 |
| 2 (57 / 56,906) | 44 / 20 | 44 / 16 | 44 / 16 | 44 / 18 |
| 3 (75 / 56,887) | 61 / 33 | 61 / 36 | 61 / 33 | 61 / 34 |

The [reviewed results](forest-catboost-blend-results.json) verify 12 source score vectors, reconstruct all 12 persisted combined evaluation vectors and independently check 24 validation/evaluation operating points. All 184 local tests pass. No new classifier fits or base-model predictions were required.

Blend means a weighted average of two model scores. Forest weights are fixed at 25%, 50% and 75%; the remaining weight goes to CatBoost. Each candidate receives a validation-selected threshold under the 0.1% false-positive ceiling. A fourth candidate uses only the unchanged forest. Validation chooses among all four by recall, then fewer false alarms, then fixed order with the forest first on exact ties.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.blend_forest_catboost freeze
.\.venv\Scripts\python.exe -m scripts.blend_forest_catboost evaluate
.\.venv\Scripts\python.exe -m scripts.blend_forest_catboost report
```

Successful stages freeze all twelve thresholds and three selections, complete the one-time replay and print independent reconciliation counts. Do not repeat evaluation after its marker exists. This reuses saved scores from previously explored development periods; no new training, simulated delay, independent final assessment or production claim is involved. Source models, the service and the retained candidate are unchanged.
