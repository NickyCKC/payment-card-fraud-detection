# External implementation feasibility study

Status: both source-native reproductions, nine matched fits, frozen-threshold later evaluation, independent score reconciliation, portable model copies and a local inference benchmark are complete. See [Decision 029](decisions/029-apply-pinned-community-boosting-and-feature-recipes.md).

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

## Matched application to our solution

The [matched aggregate results](external-recipe-transfer-results.json) use the same three disjoint later periods as the reference: 251 frauds and 170,635 genuine payments. Every model and threshold was frozen before later predictions. No simulated label delay is applied. These are development results on repeatedly explored two-day data, not an independent final assessment.

| Recipe | Fraud caught / 251 | Missed fraud | False alarms / 170,635 | Pooled FPR | Recall | Precision | F1 | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current daily-phase forest | 208 | 43 | 101 | 0.05919% | 82.87% | 67.31% | 0.7429 | 0 |
| Hugo LightGBM recipe | 197 | 54 | 75 | 0.04395% | 78.49% | 72.43% | 0.7533 | 0 |
| Preda CatBoost recipe | 206 | 45 | 120 | 0.07033% | 82.07% | 63.19% | 0.7140 | 0 |
| Hugo features on our forest | 207 | 44 | 122 | 0.07150% | 82.47% | 62.92% | 0.7138 | 1 |

| Period (frauds / genuine) | Reference: caught / false alarms | Hugo LightGBM | Preda CatBoost | Hugo-feature forest |
| --- | ---: | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 100 / 40 | 104 / 54 | 104 / 72 |
| 2 (57 / 56,906) | 44 / 20 | 43 / 22 | 43 / 16 | 44 / 21 |
| 3 (75 / 56,887) | 61 / 33 | 54 / 13 | 59 / 50 | 59 / 29 |

The feature-transfer forest fails the ceiling in Period 1: 72/56,842 genuine payments flagged (0.12667%). Its lower pooled rate cannot hide that breach. LightGBM and CatBoost pass each period, but neither improves capture over the reference. LightGBM has fewer false alarms and higher F1 while missing 11 additional frauds; higher F1 does not override the user's recall-first criterion. CatBoost misses two additional frauds and creates 19 more false alarms.

### What actually transferred

The same Hugo-selected 24 columns and scaling are used by LightGBM and the transfer forest within each window. Selection uses 204/204, 269/269 and 384/384 genuine/fraud training examples respectively, while classifier fitting retains all 85,439, 142,403 and 199,364 original training rows. Time is selected only in Period 2's training window. This is a learned whole-recipe representation, not a handpicked permanent feature list. The forest's existing classifier parameters remain fixed; its input view changes and therefore its nominal sqrt feature count changes as well.

All nine configured budgets were retained: 500 trees for both source boosting recipes and 300 for each forest. No Python fit warnings were recorded. LightGBM fits took 2.82-4.50 seconds, CatBoost 204.64-208.28 seconds, and transfer forests 10.78-35.89 seconds, including feature processing. Four training workers were used, and the early chronological fits overlapped the separate native run on this 20-logical-processor machine. These descriptive fit times are not a controlled inference comparison.

### Model portability and local inference

The first timing attempt exposed an issue in our new wrapper: running the training module with -m saved its Python class under __main__. Source models and frozen metrics were preserved. A checked compatibility conversion now stores derived copies under the stable scripts.run_external_recipe_transfer class path. All nine copies load in a fresh process without a training-entry-point alias, and all 18 validation/evaluation score vectors are bit-for-bit unchanged. See [portable-copy evidence](external-model-portability-results.json). This changes Python serialization references, not learned parameters, thresholds or numerical predictions.

The [within-run pipeline benchmark](external-recipe-latency-results.json) uses the last-window models and the same 100 sampled validation inputs per model, 10 warmups, one-row numeric arrays, one prediction worker/thread, one numerical thread, and randomized interleaved model order.

| Pipeline | Local p50 | Local p95 |
| --- | ---: | ---: |
| Current daily-phase forest | 23.41 ms | 80.28 ms |
| Hugo LightGBM | 4.76 ms | 13.92 ms |
| Preda CatBoost | 0.58 ms | 2.43 ms |
| Hugo-feature forest | 28.45 ms | 132.38 ms |

These measurements include recipe-specific row statistics/selection/scaling or daily-phase preprocessing and classifier inference. They exclude model/checksum loading, JSON handling, HTTP/network, history/state and durable writes. They are a local snapshot, not production latency bounds; do not compare them as identical measurements to earlier benchmarks with different call counts and conditions.

## Feasibility and adoption decision

| Approach | Fits, persists and scores? | Passes 0.1% in every period? | Decision under the current criterion |
| --- | --- | --- | --- |
| Hugo LightGBM | Yes, using verified portable copies | Yes | Feasible lower-alarm/faster tradeoff, but loses 11 captures; keep as an alternative |
| Preda CatBoost | Yes, using verified portable copies | Yes | Feasible and notably faster in the measured pipeline run, but loses two captures and adds 19 false alarms |
| Hugo features on our forest | Yes, using verified portable copies | No | Do not adopt this tested bundle; it breaches and gives no total capture gain |

**Keep the current forest as the recall-first recommendation.** CatBoost is the most interesting measured latency alternative if a future requirement prioritizes a strict request-time budget. No such latency limit was imposed in this study, so speed does not silently replace the agreed recall/FPR objective. The full feature bundle's result does not reject each row statistic individually; that would require a separate ablation.

Native and chronological results differ in training histories, populations, learned feature subsets and threshold rules; their differences cannot be attributed to one factor alone. The study establishes feasibility on these data and a concrete tradeoff, not universal superiority or future-payment performance. The original policy v1 service and separately retained original-card candidate remain unchanged. No automatic deployment or replacement is performed.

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
.\.venv\Scripts\python.exe -m scripts.materialize_external_recipe_models
.\.venv\Scripts\python.exe -m scripts.benchmark_external_recipes
```

Both fit commands can reuse verified checkpoints if interrupted. Once frozen, proceed to evaluation; do not rerun an evaluation after its start marker. Fetch checks the source hash/version and refuses silently changed sources; original snapshots and all row-level artifacts remain ignored. The nine chronological fits freeze before later predictions. Feasibility requires the 0.1% ceiling in each later period; the preserved reference catches 208/251 frauds with 101 false alarms. No current model/service is automatically replaced. Portable-copy materialization is a one-time checked conversion that refuses to overwrite existing files; retain its evidence and use the saved copies afterward. The benchmark can be rerun separately, with timing variation expected.

New optional dependencies are LightGBM 4.7.0 (MIT) and CatBoost 1.2.10 (Apache 2.0), with Graphviz/Plotly runtime dependencies pinned separately. Wheel imports, toy fits, pip check and both frozen-candidate verifiers passed without changing core versions. Current notebook/library defaults may differ from the original Kaggle execution environment. No hosted CI or production deployment is claimed.

## Verification

The native report reconciles two saved outcome vectors and original class decisions on separate author populations. The matched report independently checks 18 new and six reference vectors and 204 operating points. The portable-copy check additionally matches all 18 new vectors and loads every copy in an independent process. Six focused checks cover source row moments (including asymmetric skew), selector cutoff semantics, held-out isolation, full-row classifier training, serialized/native prediction behavior and split populations. All 171 local tests pass. New data, models, row-level outputs and logs remain outside Git. Hosted CI has not been run.
