# Fixed seed-aggregated forest and CatBoost blends

Status: fixed score rules prepared; validation freeze, later replay and reconciliation pending. See [Decision 037](decisions/037-aggregate-forest-seeds-before-catboost-blending.md).

Combine the existing forests at seeds 42, 7 and 19 using their minimum, median or mean score per payment. Weight that score at 75% and CatBoost at 25%. Include the original forest and its single-seed blend as controls. Validation selects each threshold under the 0.1% false-positive ceiling and chooses a candidate by capture, fewer false alarms and fixed order. Freeze every choice before later replay.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.blend_seed_catboost freeze
.\.venv\Scripts\python.exe -m scripts.blend_seed_catboost evaluate
.\.venv\Scripts\python.exe -m scripts.blend_seed_catboost report
```

Successful stages freeze all fifteen thresholds and three candidate selections, complete the one-time replay and print independent reconciliation counts. Do not repeat evaluation after its marker. Source data/models/scores, the service and the retained candidate remain unchanged. No new classifier fit or base-model prediction is required. Previously observed development periods and zero simulated label delay remain explicit.
