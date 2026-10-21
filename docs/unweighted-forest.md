# Unweighted forest on original training rows

Status: fixed protocol and implementation prepared; six real-data fits, later evaluation and reconciliation pending. See [Decision 035](decisions/035-isolate-unweighted-forest-training.md).

Train ordinary random forests without class weighting, at minimum leaf sizes 1 and 5. Keep the original training rows, ordinary bootstrap sampling, 300 trees, square-root split rule, seed 42 and 31 daily-phase inputs. The leaf-5 reference comparison isolates weighting; leaf 1 changes smoothing too. No SMOTE, undersampling or simulated label delay is used.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_unweighted_forest fit
.\.venv\Scripts\python.exe -m scripts.run_unweighted_forest evaluate
.\.venv\Scripts\python.exe -m scripts.run_unweighted_forest report
```

Fitting prints each training-only fit and validation result before freezing all thresholds. Incomplete fitting can resume from verified checkpoints before a complete freeze. Do not repeat evaluation after its one-time marker. Reporting checks score vectors and independently verifies metrics, then writes reviewed aggregate results and a chart. Runtime data, models, raw scores and logs stay ignored under reports/unweighted-forest. The original final assessment, service and retained candidate remain unchanged.
