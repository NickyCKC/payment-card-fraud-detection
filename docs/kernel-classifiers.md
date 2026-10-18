# RBF kernel landmark comparison

Status: protocol fixed and implementation prepared; fitting and evaluation pending. See [Decision 025](decisions/025-test-training-only-kernel-landmark-coverage.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_kernel_classifiers fit
.\.venv\Scripts\python.exe -m scripts.run_kernel_classifiers evaluate
.\.venv\Scripts\python.exe -m scripts.run_kernel_classifiers report
```

Fit uses training-only scaling and landmarks, then freezes all six models and validation thresholds before later predictions. Verified checkpoints can resume interrupted fitting. Evaluation is guarded against repetition. Models and row-level scores remain ignored under `reports/kernel-classifiers/`. No result is automatically promoted to the frozen service. The comparison uses the already explored original card dataset and zero simulated label delay.
