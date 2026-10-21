# Payment Card Fraud Detection

A payment-card fraud detection project.

**Status:** All eight implementation stages are complete. A separate clean checkout and new virtual environment reproduced the development results, restored the frozen policy, and passed all 67 tests. See the [verification record](docs/reproducibility-results.json).

The system calculates customer and terminal histories using only information available before each payment, scores it with a frozen gradient-boosting model, and returns a simulated approve/review decision. A local dashboard, explicit delayed-outcome endpoint, and SQLite event log support replay, retries, and restart recovery.

## Results

| Evidence | Result |
| --- | --- |
| Synthetic dataset | 113,798 payments; 2,454 fraud labels |
| Frozen final assessment | 268 of 375 frauds caught: **71.47% recall**, **60.63% precision** |
| Genuine final payments flagged | 174 of 14,744: **1.18% false-positive rate**, above the 1% validation target |
| Model-only prediction | Approximately 0.63 ms single-row p95 in the recorded benchmark |
| Full local scoring requests | 19-20 ms p50; 109-115 ms p95, including history/state and durable writes |
| HTTP replay consistency | Two 252-payment runs produced identical scores matching offline replay |

These are synthetic-data and local-machine results. Scores are uncalibrated. The final result was preserved without tuning the model or threshold afterward. See the [final assessment](docs/final-assessment.md), [model comparison](docs/model-comparison.md), and [service measurements](docs/scoring-api.md).

## Original-card recommendation

The original-card comparison recommends the daily-phase weighted forest: **208/251 frauds caught (82.87% recall), 101/170,635 genuine payments flagged (0.05919% FPR)**, with each of three chronological periods below the user's 0.1% ceiling. This is pooled evidence from three refits on explored data, not one deployment model or an independent final test. A separately retained last-window candidate reproduces its saved scores exactly. See the [recommendation, candidate CLI, bundle, and local timing conditions](docs/solution-recommendation.md).

The subsequent [external implementation study](docs/external-recipe-transfer.md) tested two additional authors' recipes and a direct feature transfer. Both boosting recipes ran within the observed FPR budget; CatBoost was much faster in the local pipeline benchmark, but neither alone improved fraud capture under the current criterion.

The later [joint-improvement search](docs/joint-improvement-completion.md) found a small observed gain with unanimous votes from three independently calibrated forest/CatBoost blends: **209/251 frauds caught and 98/170,635 false alarms**, with every period below 0.1% FPR. The paired audit preserves all 208 original captures, adds one and reduces false alarms by three overall. This is development evidence on repeatedly explored data; no statistical significance or future-performance guarantee is claimed. Combined-model serving latency is unmeasured, and the retained single-forest artifact/service remain unchanged.

## Start here

Use **Windows x64 and Python 3.13.14**. An existing working checkout has its local frozen artifacts. A fresh clone also needs the retained artifact bundle because the original model binary is deliberately outside Git.

Read the [clean setup and restoration guide](docs/reproducibility.md) before starting from a fresh clone. In a checkout with verified artifacts:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe -m scripts.check_project
$env:FRAUD_DB_PATH = 'data/service/state.sqlite'
.\.venv\Scripts\python.exe -m uvicorn service.api:app --host 127.0.0.1 --port 8765 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8765/` for the dashboard and `/docs` for interactive API documentation. If the local demo is already running, open it directly. The [service guide](docs/scoring-api.md) explains the current demonstration database, event ordering, outcome timing, and replay commands.

A second terminal can replay the separate demo fixture into an empty service database:

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_replay --url http://127.0.0.1:8765 --groups 240
```

## How the system works

1. Generate and validate a pinned synthetic transaction dataset.
2. Split by time and assume labels arrive seven days after each payment.
3. Build past customer spending and delayed terminal-label histories.
4. Compare fixed baselines and tree models on validation data.
5. Freeze the existing selected model, feature definitions, and threshold before final assessment.
6. Serve that unchanged policy with separate payment/outcome inputs and durable request-key deduplication.

The [architecture diagram](docs/architecture.md) shows the offline and online paths. Each [decision note](docs/decisions/) records the problem, alternatives, evidence, and limitations.

## Read the evidence

| Topic | Document |
| --- | --- |
| Recreate the environment and restore artifacts | [Reproducibility](docs/reproducibility.md) |
| Components and data boundaries | [Architecture](docs/architecture.md) |
| Dataset source and limitations | [Data card](docs/data-card.md) |
| Model purpose, inputs, evaluation, and limits | [Model card](docs/model-card.md) |
| Dates and delayed-label assumptions | [Evaluation protocol](docs/evaluation-protocol.md) |
| Initial rule and logistic reference | [Baseline results](docs/baseline-results.md) |
| Customer/terminal contribution | [History comparisons](docs/history-results.md) |
| Fixed tree comparison and prediction timing | [Model comparison](docs/model-comparison.md) |
| Weighting, undersampling, and SMOTE experiments | [Imbalance comparison](docs/imbalance-comparison.md) |
| Weighted/unweighted comparison over time | [Chronological weighting comparison](docs/temporal-weighting.md) |
| Original Kaggle notebook, no delay, matched classifier benchmark | [Notebook reproduction](docs/notebook-reproduction.md) |
| Additional community methods and matched controls | [Kaggle implementation survey](docs/kaggle-community-survey.md) |
| Three fixed candidates on identical chronological original-data partitions | [Shared benchmark](docs/common-benchmark.md) |
| The same candidates across three expanding chronological windows | [Temporal shared benchmark](docs/temporal-common-benchmark.md) |
| Missed fraud, false alarms, model agreement, and threshold failure | [Temporal error diagnosis](docs/temporal-error-analysis.md) |
| Weighted forest smoothing and the cost of full recall | [Leaf-size experiment](docs/forest-leaf-experiment.md) |
| Different regularized learners under the same operating targets | [XGBoost comparison](docs/regularized-boosting.md) |
| A fixed higher-capacity boosting intervention | [Depth-6 boosting comparison](docs/flexible-boosting.md) |
| Exact conflicts and similarity to earlier class patterns | [Feature-pattern audit](docs/feature-pattern-audit.md) |
| Training-scaled linear and neural representations | [Pattern classifiers](docs/pattern-classifiers.md) |
| Genuine-score budget calibration and conditional statistical margin | [Threshold calibration](docs/genuine-score-calibration.md) |
| Isolating elapsed, omitted, and cyclic time in the strongest forest | [Time-feature comparison](docs/forest-time-views.md) |
| Threshold-transfer gap versus fixed-model ranking limits | [Ranking headroom](docs/ranking-headroom.md) |
| Fixed mean/maximum forest-XGBoost score combinations | [Score combinations](docs/score-combination.md) |
| Smooth RBF similarity and training fraud-landmark coverage | [Kernel classifiers](docs/kernel-classifiers.md) |
| Isolating split candidate-feature coverage in the leading forest | [Feature coverage](docs/forest-feature-coverage.md) |
| Predetermined seeds and a fixed equal-weight forest mean | [Seed stability](docs/forest-seed-stability.md) |
| Selected original-card recipe, retained model, scoring and measured inference | [Solution recommendation](docs/solution-recommendation.md) |
| Source-native reproductions, matched transfer and measured latency tradeoffs | [External recipes](docs/external-recipe-transfer.md) |
| New external-implementation objective and checklist | [External study progress](docs/external-methods-progress.md) |
| Feature summaries added without removing reference inputs | [Moment-only experiment](docs/forest-moments.md) |
| Validation-frozen forest confirmation and CatBoost rescue | [Confirmation and rescue](docs/confirmation-rescue.md) |
| Keep strong forest alerts while confirming marginal decisions | [Protected confirmation](docs/protected-confirmation.md) |
| Fixed forest/CatBoost averages and validation-only candidate selection | [Forest/CatBoost blends](docs/forest-catboost-blend.md) |
| Fixed randomized split thresholds and full-row tree training | [Extra Trees comparison](docs/extra-trees.md) |
| Class weighting removed without changing training rows | [Unweighted forest comparison](docs/unweighted-forest.md) |
| Remove time inputs from unweighted forests | [Time-free unweighted comparison](docs/unweighted-timefree.md) |
| Minimum, median and mean across fixed forest seeds before CatBoost blending | [Seed/CatBoost blends](docs/seed-catboost-blend.md) |
| Independently calibrated member votes and the observed joint gain | [Seed-blend voting](docs/seed-blend-votes.md) |
| Capture and false-alarm experiment outcomes | [Joint improvement progress](docs/joint-improvement-progress.md) |
| Verified joint gain, paired changes and assessment limits | [Joint completion audit](docs/joint-improvement-completion.md) |
| Search history, strongest evidence, and assessment limits | [Optimization progress](docs/optimization-progress.md) |
| Frozen final outcome | [Final assessment](docs/final-assessment.md) |
| API, recovery, and full-request timing | [Service guide](docs/scoring-api.md) |
| Interview explanation and supported resume bullets | [Interview notes](docs/interview-notes.md) |
| Original eight-stage implementation plan | [Roadmap](docs/roadmap.md) |

Reviewed JSON summaries live in `docs/`. The original local model, CSVs, row-level predictions, service databases, backups, and generated reports are ignored. The original 67 tests passed in a separate clean checkout. After the experiment extensions, all 194 tests pass locally, including 127 new experiment checks. Portable mode includes 180 tests with all optional experiment/boosting dependencies installed; optional sampler, shared-benchmark, and XGBoost checks skip when their dependencies are absent. Hosted CI has not been executed.

## Repository structure

```text
configs/       Fixed experiments, evaluation protocol, and frozen policy
scripts/       Data preparation, experiments, verification, backup, and replay
service/       FastAPI endpoints, validated inputs, state engine, SQLite, dashboard
tests/         Data, time-safety, modeling, policy, artifact, and service checks
docs/          Cards, architecture, decisions, reviewed results, and guides
third_party/   Pinned and attributed transaction simulator
```

## Scope and integrity

The API is a local single-process prototype. It requires ordered timestamp groups and fixed seven-day outcome arrivals; arbitrary corrections, distributed state, production load behavior, cloud deployment, and real-payment operation are not implemented. The final period has already been observed and is not a fresh test for future tuning.

The repository remains private. The simulator source and required notices are preserved; see [third-party attribution](THIRD_PARTY_NOTICES.md) and [LICENSE](LICENSE). Current source and documentation omit personal attribution. Historical commits have not been rewritten; publication requires a separate history/content review.

Dashboard HTTP responses, endpoints, and JavaScript syntax were checked. Browser automation was unavailable for visual inspection or a screenshot. No visual QA is claimed.
