# Regularized XGBoost comparison

Status: settings fixed and implementation prepared; fitting and evaluation pending. Compare unweighted and training-ratio-weighted XGBoost with the saved leaf-size-5 weighted forest, using the same three chronological windows and zero label delay. See [Decision 017](decisions/017-regularized-boosting-comparison.md).

In the existing Python environment from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps xgboost==3.4.1
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.run_regularized_boosting fit
.\.venv\Scripts\python.exe -m scripts.run_regularized_boosting evaluate
.\.venv\Scripts\python.exe -m scripts.run_regularized_boosting report
```

For a new environment, install `requirements-boosting.txt`. Completed fit checkpoints support resumption. All six new models and validation FPR/recall thresholds freeze before later predictions. Runtime data, models, and scores remain ignored in `reports/regularized-boosting/`. The saved reference, leaf experiment, and original policy are preserved.
