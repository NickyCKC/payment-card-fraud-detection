# Fixed forest–XGBoost score combinations

Status: implementation prepared; validation freeze and evaluation pending. See [Decision 024](decisions/024-test-fixed-forest-boosting-combinations.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.combine_saved_scores freeze
.\.venv\Scripts\python.exe -m scripts.combine_saved_scores evaluate
.\.venv\Scripts\python.exe -m scripts.combine_saved_scores report
```

The first command fixes all six validation thresholds and three rule selections. The second replays the already observed later scores once; do not restart it against an existing evaluation marker. The third reconstructs decisions and counts independently and exports aggregate results. Models and combined row-level scores remain ignored. No original service change, new fit, new base-model prediction, or fresh final assessment is implied.
