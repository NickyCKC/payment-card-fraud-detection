# Moment-only forest experiment

Status: protocol and implementation prepared; real-data fitting/evaluation pending. See [Decision 030](decisions/030-isolate-moments-without-dropping-reference-features.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_moments fit
.\.venv\Scripts\python.exe -m scripts.run_forest_moments evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_moments report
```

Six models freeze before later predictions. Verified incomplete fitting can resume; evaluation must not be repeated after its marker. Models, raw scores and logs remain ignored under reports/forest-moments. The source-native, current service and retained candidate are preserved. The strict joint comparison target is more than 208 frauds caught and fewer than 101 false alarms, with at most 0.1% FPR in every period.
