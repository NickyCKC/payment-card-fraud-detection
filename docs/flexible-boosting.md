# Higher-capacity XGBoost comparison

Status: protocol fixed and implementation prepared; fitting and evaluation pending. Test depth 6, minimum child weight 1, and L2 regularization 1, with unweighted and training-ratio-weighted variants. All other settings, data, windows, and zero-delay assumptions are unchanged from the conservative setup. See [Decision 018](decisions/018-higher-capacity-boosting.md).

From the repository root with `requirements-boosting.txt` installed:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_flexible_boosting fit
.\.venv\Scripts\python.exe -m scripts.run_flexible_boosting evaluate
.\.venv\Scripts\python.exe -m scripts.run_flexible_boosting report
```

Verified completed checkpoints are skipped when resuming `fit`. All six new fits and their validation operating points freeze before later predictions. Reports, models, and score vectors remain ignored under `reports/flexible-boosting/`. The original service and all earlier experiments remain intact.
