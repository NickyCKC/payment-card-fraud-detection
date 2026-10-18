# Daily-phase forest split feature coverage

Status: protocol fixed and implementation prepared; fitting and evaluation pending. See [Decision 026](decisions/026-isolate-forest-split-feature-coverage.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_feature_coverage fit
.\.venv\Scripts\python.exe -m scripts.run_forest_feature_coverage evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_feature_coverage report
```

The six new fits use the original card data, zero simulated label delay, identical chronological windows, and the preserved daily-phase forest parameters with only max_features changed. All model/validation choices freeze before later predictions. Verified checkpoints can resume interrupted fitting. Do not repeat evaluation after its start marker. Models and row-level scores remain ignored under `reports/forest-feature-coverage/`.
