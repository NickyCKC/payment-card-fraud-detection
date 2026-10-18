# Weighted forest time-feature comparison

Status: six fits, frozen-threshold evaluation, and independent score reconciliation complete. Compare the saved leaf-5 forest with a time-free view and a fixed 24-hour relative phase. All PCA and raw amount inputs, forest parameters, chronological rows, and zero-delay assumptions remain unchanged. See [Decision 022](decisions/022-isolate-forest-time-representation.md).

Across the three disjoint later periods there are 251 frauds and 170,635 genuine payments. Each model uses its own training fit and validation-frozen threshold per period; these totals describe a development recipe, not a single deployment model.

| Time representation | Fraud caught | Missed fraud | False alarms | Actual FPR | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original elapsed time | 207 | 44 | 94 | 0.05509% | 68.77% | 82.47% | 0.7500 |
| Omit time | 207 | 44 | 89 | 0.05216% | 69.93% | 82.47% | 0.7569 |
| 24-hour relative phase | 208 | 43 | 101 | 0.05919% | 67.31% | 82.87% | 0.7429 |

All primary policies remain below the user's 0.1% ceiling in every period. The cyclic variant is the highest-capture eligible recipe observed so far, with one additional fraud caught and seven additional false alarms compared with the original reference. Omitting time has the best pooled F1 here, with five fewer false alarms and unchanged total capture. These small differences on extensively explored data do not establish a repeatable improvement or justify changing the frozen service.

| Period (frauds / genuine) | Original: caught / false alarms | Omit time | Relative phase |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 39 | 102 / 32 | 103 / 48 |
| 2 (57 / 56,906) | 44 / 21 | 44 / 23 | 44 / 20 |
| 3 (75 / 56,887) | 60 / 34 | 61 / 34 | 61 / 33 |

The largest primary FPR is 0.08444% (relative phase, Period 1). The thresholds targeting 100% validation recall flag every later genuine payment for all three representations. Even a hindsight threshold selected using evaluation labels requires 100% FPR in Periods 1 and 3; Period 2 requires 45.44%, 100%, and 51.91%, respectively. Those hindsight figures are diagnostics only. Neither time change solves full capture within the required budget.

![Later-period recall, false alarms, and full-recall cost](forest-time-views.png)

The [reviewed aggregate results](forest-time-views-results.json) reconcile 12 new and six preserved score vectors, with 153 operating points independently checked. All 137 local tests pass. No fresh final assessment, production latency benchmark, or real-world deployment is claimed. The data spans only two days and has been repeatedly explored; independent longer-period evidence is still needed.

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_time_views fit
.\.venv\Scripts\python.exe -m scripts.run_forest_time_views evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_time_views report
```

All six new models and validation thresholds freeze before later predictions. Interrupted fitting can resume from verified checkpoints; evaluation is guarded against repetition. Local models and score vectors remain ignored under `reports/forest-time-views/`. No result is automatically promoted to the original service. The cyclic phase is not a verified real-world local clock.
