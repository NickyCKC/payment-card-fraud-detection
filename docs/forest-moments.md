# Moment-only forest experiment

Status: six fits and one-time frozen-threshold evaluation complete. See [Decision 030](decisions/030-isolate-moments-without-dropping-reference-features.md).

The experiment preserves all 31 reference inputs and appends statistics across V1 through V28: either standard deviation alone or mean, standard deviation and skewness. These summarize the spread and shape of each transaction's transformed inputs. Training rows, forest parameters and chronological partitions stay fixed; no simulated label delay is used.

Across the same 251 frauds and 170,635 genuine payments:

| Recipe | Fraud caught | Missed fraud | False alarms | Recall | Actual FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 208 | 43 | 101 | 82.87% | 0.05919% |
| Add standard deviation | 207 | 44 | 96 | 82.47% | 0.05626% |
| Add all three moments | 206 | 45 | 76 | 82.07% | 0.04454% |

| Period (frauds / genuine) | Reference: caught / false alarms | Add standard deviation | Add three moments |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 103 / 40 | 103 / 33 |
| 2 (57 / 56,906) | 44 / 20 | 44 / 24 | 44 / 20 |
| 3 (75 / 56,887) | 61 / 33 | 60 / 32 | 59 / 23 |

All recipes meet the 0.1% ceiling in each period. Neither addition improves both capture and false alarms. The three-moment variant removes 25 false alarms but misses two additional frauds; it is a tradeoff, not the preferred replacement under the maximum-recall objective. These are separately refitted development recipes on repeatedly explored data, not a fresh final assessment or evidence of production performance.

The [reviewed results](forest-moments-results.json) reconcile 12 new score vectors and six preserved reference vectors, with 153 operating points independently checked. All 178 local tests pass. Both retained frozen policies pass their integrity checks.

![Recall, false alarms and diagnostic full-recall costs](forest-moments.png)

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_moments fit
.\.venv\Scripts\python.exe -m scripts.run_forest_moments evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_moments report
```

Six models freeze before later predictions. Verified incomplete fitting can resume; evaluation must not be repeated after its marker. Models, raw scores and logs remain ignored under reports/forest-moments. The source-native, current service and retained candidate are preserved. The strict joint comparison target is more than 208 frauds caught and fewer than 101 false alarms, with at most 0.1% FPR in every period.
