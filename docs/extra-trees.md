# Extra-randomized trees comparison

Status: fixed protocol and implementation prepared; six real-data fits, evaluation and reconciliation pending. See [Decision 034](decisions/034-test-extra-randomized-trees.md).

Two Extra Trees recipes use minimum leaf sizes 1 and 5, the same 31 daily-phase inputs and all original training rows without bootstrap sampling. Keep the reference's 300 trees, balanced weights, square-root feature rule and seed 42. Six models use the existing three expanding chronological windows. This tests a different tree learner and sampling recipe, not a pure isolated threshold-randomization effect.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_extra_trees fit
.\.venv\Scripts\python.exe -m scripts.run_extra_trees evaluate
.\.venv\Scripts\python.exe -m scripts.run_extra_trees report
```

Fitting prints each training-only fit and its validation results, then freezes every threshold. An interrupted fit can resume only from verified checkpoints before the complete freeze. Evaluation is one-time: do not restart after its marker. Reporting checks saved score vectors and independent metrics before producing reviewed aggregate JSON and a comparison chart. Runtime data, models and raw scores remain ignored under reports/extra-trees. No original final evaluator, service or retained candidate is changed.
