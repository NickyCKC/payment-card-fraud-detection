# Three-window original-data comparison

Status: protocol fixed and implementation prepared; fitting and evaluation pending. The three unchanged candidates are histogram gradient boosting, ordinary class-weighted random forest, and random forest with training-only SMOTE. See [Decision 014](decisions/014-expanding-original-data-windows.md) for the reasoning and limitations.

The first window trains on the earliest 30% of transactions, validates on the next 10%, and evaluates on the next 20%. The following windows expand training to 50% and 70%, each followed by 10% validation and 20% evaluation. Evaluation rows do not overlap. Every boundary preserves complete timestamp groups. There is **no simulated label delay**.

From the repository root in PowerShell, with the existing optional experiment dependencies installed:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_temporal_common_benchmark fit
.\.venv\Scripts\python.exe -m scripts.run_temporal_common_benchmark evaluate
```

The `fit` phase supports resumption: completed model checkpoints are verified and skipped. All nine models and validation thresholds are frozen in `reports/temporal-common-benchmark/freeze.json` before evaluation can start. Evaluation is guarded against repetition. Runtime reports, data, row-level scores, and model files remain ignored. The previous shared benchmark and original frozen policy are preserved.
