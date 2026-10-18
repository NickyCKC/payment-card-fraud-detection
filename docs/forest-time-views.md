# Weighted forest time-feature comparison

Status: protocol fixed and implementation prepared; fitting and evaluation pending. Compare the saved leaf-5 forest with a time-free view and a fixed 24-hour relative phase. All PCA and raw amount inputs, forest parameters, chronological rows, and zero-delay assumptions remain unchanged. See [Decision 022](decisions/022-isolate-forest-time-representation.md).

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_time_views fit
.\.venv\Scripts\python.exe -m scripts.run_forest_time_views evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_time_views report
```

All six new models and validation thresholds freeze before later predictions. Interrupted fitting can resume from verified checkpoints; evaluation is guarded against repetition. Local models and score vectors remain ignored under `reports/forest-time-views/`. No result is automatically promoted to the original service. The cyclic phase is not a verified real-world local clock.
