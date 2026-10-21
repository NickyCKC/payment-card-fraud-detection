# Unweighted forests without time inputs

Status: six fits, frozen-threshold evaluation and independent reconciliation complete. See [Decision 036](decisions/036-remove-time-from-unweighted-forests.md).

Across the identical 251 frauds and 170,635 genuine payments:

| Recipe | Fraud caught | Missed fraud | False alarms | Actual FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Balanced time-free comparator | 207 | 44 | 89 | 0.05216% | 0 |
| Unweighted time-free leaf 1 | 209 | 42 | 275 | 0.16116% | 1 |
| Unweighted time-free leaf 5 | 208 | 43 | 270 | 0.15823% | 1 |

| Period (frauds / genuine) | Balanced time-free: caught / false alarms | Unweighted leaf 1 | Unweighted leaf 5 |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 102 / 32 | 107 / 235 | 107 / 230 |
| 2 (57 / 56,906) | 44 / 23 | 43 / 18 | 43 / 20 |
| 3 (75 / 56,887) | 61 / 34 | 59 / 22 | 58 / 20 |

Reject both. Period 1 FPR reaches 0.41343% and 0.40463%, above the ceiling. Compared with the corresponding unweighted daily-phase recipes, time removal adds 40 false alarms at leaf 1 with unchanged total capture, or three false alarms at leaf 5 with one more capture. Removing phase therefore does not solve the observed failure. The biased training-importance diagnostic motivated a hypothesis rather than demonstrating its cause.

The overall daily-phase reference remains 208 / 101; neither new recipe improves both measures against that reference. The [reviewed results](unweighted-timefree-results.json) reconcile 12 new and six reference score vectors with 153 independently checked operating points. All 194 local tests pass. No original final assessment, independent future-payment evidence or production effect is claimed.

![Time-free unweighted capture, false alarms and full-recall diagnostics](unweighted-timefree.png)

Remove Time entirely from the unweighted forests, leaving V1 through V28 and raw Amount. Keep ordinary bootstrap sampling, 300 trees, square-root split features and seed 42; test fixed minimum leaf sizes 1 and 5. The direct balanced time-free comparator records 207 captures / 89 false alarms; the overall daily-phase reference remains 208 / 101. The strict joint target uses that overall reference, not a newly lowered bar.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_unweighted_timefree fit
.\.venv\Scripts\python.exe -m scripts.run_unweighted_timefree evaluate
.\.venv\Scripts\python.exe -m scripts.run_unweighted_timefree report
```

Successful fitting prints each training-only fit and validation result before freezing every model and threshold. An incomplete fit may resume from verified checkpoints before complete freeze. Do not repeat evaluation after its one-time marker. Reporting reconciles saved scores and independent metrics, writing reviewed aggregate JSON and a comparison figure. Runtime models, raw scores, data and logs stay ignored under reports/unweighted-timefree. The original final evaluator, service and retained candidate are unchanged.
