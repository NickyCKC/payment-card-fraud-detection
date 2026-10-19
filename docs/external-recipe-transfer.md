# External implementation feasibility study

Status: two sources inspected and pinned; recipe implementation, six focused checks, dependency installation and native population checks passed. Native and matched chronological fitting/evaluation remain pending. See [Decision 029](decisions/029-apply-pinned-community-boosting-and-feature-recipes.md).

The selected paths are [Hugo Matalonga's LightGBM plus row statistics/feature selection](https://www.kaggle.com/code/hmatalonga/credit-card-fraud-detection-with-lightgbm) and [Gabriel Preda's CatBoost section](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models). The latter was explicitly excluded from the previous community survey. Both use the original card dataset. Their source hashes, versions, cells and configurations are fixed in [the protocol](../configs/external_recipe_transfer.json).

Hugo undersamples only to select columns, then trains on every original training payment. The study preserves that distinction and applies the same representation to our current forest as an explicit transfer control. Preda's full 500-iteration, depth-12 model is retained. No original source is executed as arbitrary notebook code; the selected modeling paths are independently implemented, with current-version and resource adaptations documented.

## Native source populations

| Source | Training payments / frauds | Author evaluation payments / frauds |
| --- | ---: | ---: |
| Hugo | 227,845 / 394 | 56,962 / 98, stratified test |
| Preda CatBoost | 182,276 / 290 | 45,569 / 102, validation |

Preda's separate 56,962-payment test remains unused for this native CatBoost path. Native author class predictions and hard-prediction AP/ROC semantics are recorded alongside continuous-score metrics. These populations must not be merged or treated as our chronological benchmark. Author plots, unused baseline cross-validation and unused parameter searches are outside this recipe-level scope; no historical published-number match is promised.

## Commands

From the repository root in PowerShell, with the original verified CSV present:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-external.txt
.\.venv\Scripts\python.exe -m scripts.run_external_recipe_transfer fetch-sources
.\.venv\Scripts\python.exe -m scripts.reproduce_external_recipes fit
.\.venv\Scripts\python.exe -m scripts.reproduce_external_recipes evaluate
.\.venv\Scripts\python.exe -m scripts.reproduce_external_recipes report
.\.venv\Scripts\python.exe -m scripts.run_external_recipe_transfer fit
.\.venv\Scripts\python.exe -m scripts.run_external_recipe_transfer evaluate
.\.venv\Scripts\python.exe -m scripts.run_external_recipe_transfer report
```

Both fit commands can reuse verified checkpoints if interrupted. Once frozen, proceed to evaluation; do not rerun an evaluation after its start marker. Fetch checks the source hash/version and refuses silently changed sources; original snapshots and all row-level artifacts remain ignored. The nine chronological fits freeze before later predictions. Feasibility requires the 0.1% ceiling in each later period; the preserved reference catches 208/251 frauds with 101 false alarms. No current model/service is automatically replaced.

New optional dependencies are LightGBM 4.7.0 (MIT) and CatBoost 1.2.10 (Apache 2.0), with Graphviz/Plotly runtime dependencies pinned separately. Wheel imports, toy fits, pip check and both frozen-candidate verifiers passed without changing core versions. Current notebook/library defaults may differ from the original Kaggle execution environment. No hosted CI or production deployment is claimed.
