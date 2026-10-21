# Unweighted forests without time inputs

Status: fixed protocol and implementation prepared; six real-data fits, evaluation and independent reconciliation pending. See [Decision 036](decisions/036-remove-time-from-unweighted-forests.md).

Remove Time entirely from the unweighted forests, leaving V1 through V28 and raw Amount. Keep ordinary bootstrap sampling, 300 trees, square-root split features and seed 42; test fixed minimum leaf sizes 1 and 5. The direct balanced time-free comparator records 207 captures / 89 false alarms; the overall daily-phase reference remains 208 / 101. The strict joint target uses that overall reference, not a newly lowered bar.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_unweighted_timefree fit
.\.venv\Scripts\python.exe -m scripts.run_unweighted_timefree evaluate
.\.venv\Scripts\python.exe -m scripts.run_unweighted_timefree report
```

Successful fitting prints each training-only fit and validation result before freezing every model and threshold. An incomplete fit may resume from verified checkpoints before complete freeze. Do not repeat evaluation after its one-time marker. Reporting reconciles saved scores and independent metrics, writing reviewed aggregate JSON and a comparison figure. Runtime models, raw scores, data and logs stay ignored under reports/unweighted-timefree. The original final evaluator, service and retained candidate are unchanged.
