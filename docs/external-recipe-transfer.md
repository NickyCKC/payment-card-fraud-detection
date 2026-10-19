# External implementation feasibility study

Status: both source-native recipe fits/evaluations and saved-score reconciliation complete. The matched chronological run is active; no later-period results are claimed yet. See [Decision 029](decisions/029-apply-pinned-community-boosting-and-feature-recipes.md).

The selected paths are [Hugo Matalonga's LightGBM plus row statistics/feature selection](https://www.kaggle.com/code/hmatalonga/credit-card-fraud-detection-with-lightgbm) and [Gabriel Preda's CatBoost section](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models). The latter was explicitly excluded from the previous community survey. Both use the original card dataset. Their source hashes, versions, cells and configurations are fixed in [the protocol](../configs/external_recipe_transfer.json).

Hugo undersamples only to select columns, then trains on every original training payment. The study preserves that distinction and applies the same representation to our current forest as an explicit transfer control. Preda's full 500-iteration, depth-12 model is retained. No original source is executed as arbitrary notebook code; the selected modeling paths are independently implemented, with current-version and resource adaptations documented.

## Native source populations

| Source | Training payments / frauds | Author evaluation payments / frauds |
| --- | ---: | ---: |
| Hugo | 227,845 / 394 | 56,962 / 98, stratified test |
| Preda CatBoost | 182,276 / 290 | 45,569 / 102, validation |

Preda's separate 56,962-payment test remains unused for this native CatBoost path. Native author class predictions and hard-prediction AP/ROC semantics are recorded alongside continuous-score metrics. These populations must not be merged or treated as our chronological benchmark. Author plots, unused baseline cross-validation and unused parameter searches are outside this recipe-level scope; no historical published-number match is promised.

## Verified source-native recipe outcomes

The [native aggregate record](external-recipe-native-results.json) preserves each source population and actual default predictions. These are independent recipe implementations with pinned current libraries; they are not matches to historical published notebook outputs.

| Native recipe | Fraud caught / available | False alarms / genuine | Precision | Recall | F1 | Continuous-score AP | Hard-prediction AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hugo LightGBM, stratified test | 79 / 98 | 5 / 56,864 | 94.05% | 80.61% | 0.8681 | 0.8358 | 0.7585 |
| Preda CatBoost, validation | 73 / 102 | 4 / 45,467 | 94.81% | 71.57% | 0.8156 | 0.8132 | 0.6791 |

Hugo's printed AP/ROC calculations use hard class predictions. We retain those (hard ROC 0.9030) and separately report continuous-score AP/ROC (score ROC 0.9650). Preda's original CatBoost ROC also uses hard predictions (0.8578 here, versus continuous-score ROC 0.9843). The source metric names must not be silently interpreted as continuous-score ranking metrics.

Both native fits used their full 500-tree budgets and recorded no Python training warnings. Hugo selected 24 columns, including all three row statistics, using 394 fraud and 394 genuine training rows for correlation selection; the classifier and scaler used all 227,845 training payments. CatBoost used the original 182,276-row training population with no evaluation set or validation stopping. Saved models reproduce training-check scores exactly after loading. These outcomes establish technical reproducibility of the selected recipes on the native populations, not superiority to our model on matched chronological data.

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
