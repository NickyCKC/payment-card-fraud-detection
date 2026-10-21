# Fixed forest and CatBoost score blends

Status: three fixed blend weights and a forest control prepared; validation freeze and later replay pending. See [Decision 033](decisions/033-test-fixed-forest-catboost-score-blends.md).

Blend means a weighted average of two model scores. Forest weights are fixed at 25%, 50% and 75%; the remaining weight goes to CatBoost. Each candidate receives a validation-selected threshold under the 0.1% false-positive ceiling. A fourth candidate uses only the unchanged forest. Validation chooses among all four by recall, then fewer false alarms, then fixed order with the forest first on exact ties.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.blend_forest_catboost freeze
.\.venv\Scripts\python.exe -m scripts.blend_forest_catboost evaluate
.\.venv\Scripts\python.exe -m scripts.blend_forest_catboost report
```

Successful stages freeze all twelve thresholds and three selections, complete the one-time replay and print independent reconciliation counts. Do not repeat evaluation after its marker exists. This reuses saved scores from previously explored development periods; no new training, simulated delay, independent final assessment or production claim is involved. Source models, the service and the retained candidate are unchanged.
