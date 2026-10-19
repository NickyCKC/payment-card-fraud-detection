# Daily-phase forest seed stability

Status: protocol fixed and implementation prepared; fitting, combined freeze, and evaluation pending. See [Decision 027](decisions/027-check-forest-randomness-and-fixed-seed-mean.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_seed_stability fit
.\.venv\Scripts\python.exe -m scripts.run_forest_seed_stability evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_seed_stability report
```

Fit produces six new individual checkpoints and then freezes their validation decisions plus the fixed three-seed mean. It can resume verified incomplete fits or finish a missing mean freeze after individual freezing. Evaluation is guarded against repetition; do not rerun after its marker. Report checks original source models, all member rows/scores, and reconstructed means before exporting aggregate results. Model binaries and row-level outputs stay ignored under `reports/forest-seed-stability/`. No original-service promotion or fresh-final claim is implied.
