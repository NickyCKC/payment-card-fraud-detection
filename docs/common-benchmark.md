# Shared chronological card-fraud benchmark

Status: implementation prepared; real-data fitting and evaluation pending. See [Decision 013](decisions/013-common-original-data-benchmark.md) for the predeclared protocol, alternatives, and limitations.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_common_benchmark fit
.\.venv\Scripts\python.exe -m scripts.run_common_benchmark evaluate
```

The first command fits the three fixed candidates and freezes validation thresholds. If fitting is interrupted, repeat the first command: verified completed checkpoints are skipped. Once `freeze.json` exists, proceed to evaluation. The second command scores the later block and measures warmed prediction calls. Evaluation is guarded against repeat runs. All data, models, row-level scores, and runtime reports remain ignored under `data/` and `reports/`. The original frozen synthetic policy is not changed.
