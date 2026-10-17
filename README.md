# Payment Card Fraud Detection

A payment-card fraud detection project.

**Status: Stages 1-7 complete.** Data preparation, evaluation, feature/model comparisons, a frozen policy and final assessment, a local scoring API, durable event replay, and a demonstration dashboard are implemented. Final reproducibility/documentation consolidation remains Stage 8.

## Run the local service

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
$env:FRAUD_DB_PATH = 'data/service/state.sqlite'
.\.venv\Scripts\python.exe -m uvicorn service.api:app --host 127.0.0.1 --port 8765 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8765/` for the dashboard and `/docs` for API documentation. The API needs the original frozen local model and generated artifacts; see the [service guide](docs/scoring-api.md) for prerequisites, current demonstration database, replay commands, and state rules. Use the existing server if one is already running on this port.

The service accepts payments separately from delayed outcomes, rejects out-of-order/conflicting requests, and recovers history and original responses from SQLite. Two HTTP demo runs produced identical scores matching offline replay. Full scoring-request latency measured about 19-20 ms p50 and 109-115 ms p95 on the local machine, including feature/state work and durable writes. All 63 tests pass. See [decision 007](docs/decisions/007-scoring-api-and-state.md) for the design and limitations.

## Run the data setup

Run these commands in this repository using Windows PowerShell and Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The default setup produces 113,798 synthetic transactions, including 2,454 fraud labels. Generated CSV and metadata files stay in `data/raw/`, outside Git. The simulator is included at a fixed upstream revision; data generation does not download or execute a notebook.

Read the [data summary](docs/data-summary.md), [data card](docs/data-card.md), and [dataset decision](docs/decisions/001-initial-dataset.md) for measured checks and limitations. See [third-party notices](THIRD_PARTY_NOTICES.md) and [LICENSE](LICENSE) for source attribution and licensing.

Prepare chronological evaluation files with:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_splits.py
```

The [evaluation protocol](docs/evaluation-protocol.md) describes the fixed dates, seven-day label-delay assumption, and prediction-history rules. The [split decision](docs/decisions/002-chronological-evaluation.md) explains why they were chosen. Generated split files remain outside Git.

Fit and compare the amount rule and logistic-regression baselines with:

```powershell
.\.venv\Scripts\python.exe scripts\run_baselines.py
```

Read the [baseline results](docs/baseline-results.md) and [baseline decision](docs/decisions/003-simple-baselines.md). At the primary validation false-positive limit of 1%, the amount rule catches 270 of 710 frauds and flags 262 genuine payments; logistic regression catches 273 and flags 266. Neither method has been evaluated on the final test.

Compare customer spending and delayed terminal-history features with:

```powershell
.\.venv\Scripts\python.exe scripts\run_history_experiments.py
```

Read the [history results](docs/history-results.md) and [feature decision](docs/decisions/004-behavioral-features.md). At the same validation limit, combined features catch 372 of 710 frauds and flag 275 genuine payments. Stage 4 established 39 passing tests. These comparisons used validation data only.

Compare fixed tree models, measure prediction calls, and inspect validation errors with:

```powershell
.\.venv\Scripts\python.exe scripts\compare_models.py
```

Read the [model comparison](docs/model-comparison.md) and [comparison decision](docs/decisions/005-model-comparison.md). Gradient boosting catches 436 of 710 validation frauds and flags 276 genuine payments at the primary 1% false-positive limit. The shallow tree offers fewer false positives and faster prediction with lower recall. Stage 5 established 43 passing tests.

## Frozen policy and completed final assessment

Policy v1 uses the selected gradient-boosting model, 12 fixed features, and threshold `0.8649648578340251` for simulated approve/review decisions. The frozen policy was committed before final access. Read the [final assessment](docs/final-assessment.md) and [policy decision](docs/decisions/006-frozen-policy-and-final-assessment.md).

On 15,119 final-period transactions, it caught **268 of 375 frauds (71.47% recall)**, missed 107, and flagged 174 genuine payments. Precision was 60.63%; 442 payments were sent to simulated review. **The final false-positive rate was 1.18%, exceeding the 1% validation target.** The model and threshold were preserved without test-driven tuning. Results are synthetic, and scores are not claimed to be calibrated probabilities.

All 49 tests pass. The final assessment has already been performed; inspect its saved results rather than using it as a fresh test. Verification commands and artifact locations are in the assessment report. The model binary and detailed prediction files stay local and outside Git.

## The question we want to answer

> Which model catches the most fraud at an acceptable false-positive rate and decision latency?

We will build a reproducible experiment pipeline first, then a small service that scores simulated transactions. The aim is to understand and explain our choices, not simply produce an impressive accuracy number.

## What the finished demonstration will do

Submit or replay a simulated card transaction. The service will calculate features using available history, apply the selected model and threshold, and return:

- A fraud-risk score (a probability only if calibration supports that interpretation).
- A simulated approve/review decision.
- Processing time and model version.
- Diagnostic information for inspecting the result.

The dashboard will show the trade-off between fraud detection and legitimate transactions flagged. It will not connect to payment networks or block real payments.

## How decisions will be explained

For every meaningful decision, record these five things:

1. **Problem:** What are we trying to solve?
2. **Alternatives:** What other approaches did we consider?
3. **Choice and reason:** Why did we choose this approach?
4. **Evidence:** What result or check supports the choice?
5. **Limitations:** When might the choice fail or need revisiting?

Keep a short decision log in `docs/decisions/`. Explain new terms in plain language. At the end of each stage, write an interview explanation: what was built, why, what was measured, and what remains uncertain.

Example: "I split transactions by time because the model will predict future payments. A random split could mix later behaviour into training and produce an unrealistic estimate."

## Initial dataset direction

Start with the transaction simulator from the [Fraud Detection Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).

It supplies interpretable fields such as customer ID, merchant-terminal ID, timestamp, amount, and a fraud label, with time-dependent simulated fraud scenarios. These support behavioural features and chronological experiments.

**Why synthetic data initially?** It lets us understand the known fraud scenarios, reproduce experiments, and inspect how transaction history affects predictions. Real card data is sensitive and public datasets can hide important feature meanings.

**Limitation:** Detecting simulator-defined patterns does not establish performance on real payment-card fraud. Synthetic results must always be labeled as such. A second dataset can be considered later if its provenance, access terms, and evaluation protocol are suitable.

Before copying simulator code or downloading data, inspect its applicable license and attribution requirements. Preserve required notices. Do not assume data can be redistributed just because it can be downloaded.

Useful references:

- [Transaction simulator](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html)
- [Baseline feature transformation](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineFeatureTransformation.html)
- [Baseline modeling and label availability](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html)
- [Validation strategies](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_5_ModelValidationAndSelection/ValidationStrategies.html)

## Roadmap

Complete and verify each stage before starting the next. A stage may contain several small commits.

### Stage 1 - Data and project foundations

**Build:** A minimal Python environment, reproducible data-generation/loading command, data validation, and concise exploratory analysis.

**Learn:** What a transaction record contains, why fraud labels are rare, and how to inspect a dataset before modeling.

**Tasks:**

- Check the simulator's license and document source, version, configuration, and random seed.
- Start with a manageable dataset size; increase it only when the pipeline works.
- Validate schemas, timestamps, unique transaction IDs, labels, missing values, and row counts.
- Examine fraud rate, amount distributions, and changes over time.
- Document which fields are available at decision time and which are labels or simulator-only information.
- Do not use the simulator's fraud scenario or hidden generation rules as input features.

**Complete when:** A clean setup can recreate the same dataset, validation catches malformed records, and a data card describes the source and limitations.

**Suggested commit:** `Add reproducible transaction data setup and validation`

### Stage 2 - Chronological evaluation

**Build:** A fixed training, validation, and final-test split based on transaction time.

**Learn:** Data leakage, model selection, and why future information cannot help predict the past.

**Tasks:**

- Choose time windows after inspecting the dataset; record dates, counts, and fraud counts.
- Fit preprocessing only on training data.
- Specify an explicit label-availability delay for fraud-history features and training eligibility. Treat any chosen delay as a modeling assumption.
- Define how past legitimate/unlabeled transactions may update behavioural history during replay.
- Use validation data to choose models and thresholds. Keep final-test labels out of tuning.
- Check that historical features exclude the current transaction and all later transactions.

**Complete when:** Splits are reproducible, have enough cases for meaningful measurement, and leakage checks pass.

**Suggested commit:** `Add chronological splits and leakage checks`

### Stage 3 - Simple baselines and metrics

**Build:** A simple transaction rule and a logistic-regression baseline with a common evaluation command.

**Learn:** Precision, recall, false positives, class imbalance, and decision thresholds.

**Tasks:**

- Compare every method on the same split and evaluation rules.
- Report fraud recall, precision, false-positive rate, confusion counts, and a clearly defined precision-recall summary.
- Select a target false-positive rate or review budget on validation data; report what happens on later data using that frozen threshold.
- Report uncertainty where sample counts permit it, and always show the number of fraud cases evaluated.
- Include overall accuracy only as supporting context, never as the headline result.
- If using class weights, calculate them from training data. Do not resample validation or test data to make results look better.

**Complete when:** Baseline results are reproducible and we can explain the practical meaning of each metric.

**Suggested commit:** `Implement rule and logistic regression baselines`

### Stage 4 - Behavioural features

**Build:** Features describing customer spending and merchant-terminal history.

**Learn:** Feature engineering and the difference between detecting patterns and accidentally reading future labels.

**Examples to test:**

- Number of transactions in a recent time window.
- Amount compared with the customer's previous spending.
- Average historical amount and time since the previous transaction.
- Merchant-terminal fraud history using only labels available before the decision.
- Explicit handling of new customers and terminals without history.

**Tasks:** Compare feature groups with the baseline, document whether each helps, and test online-style calculations against offline replay.

**Complete when:** Features are time-safe, reproducible, and supported by measured comparisons.

**Suggested commit:** `Add historical spending features and ablation results`

### Stage 5 - Model comparison and error analysis

**Build:** A controlled comparison of simple baselines, a tree-based model, and gradient boosting.

**Learn:** Experimental design, overfitting, model complexity, and accuracy-latency trade-offs.

**Tasks:**

- Introduce models incrementally; select a specific library when this stage needs it.
- Set a reasonable experiment budget and log seeds, configurations, feature versions, and outcomes.
- Compare detection at the same validation-selected false-positive target or review budget.
- Measure model-only prediction latency on the same hardware, including batch size, warm-up, repeated runs, and p50/p95.
- Inspect missed fraud and legitimate transactions flagged incorrectly; compare performance over time and across supported groups.
- Separate meaningful improvements from noise. Keep simpler models if extra complexity does not justify itself.

**Complete when:** A comparison table and written recommendation explain the selected model and its trade-offs.

**Suggested commit:** `Compare fraud models and document error analysis`

### Stage 6 - Decision policy and final offline assessment

**Build:** A transparent rule translating model scores into simulated approve/review decisions.

**Learn:** A model score is not a business decision; thresholds determine operational consequences.

**Tasks:**

- Choose thresholds on validation data and freeze them before final testing.
- Evaluate score calibration if displaying scores as probabilities.
- Show review volume, legitimate transactions flagged, and fraud missed.
- Optionally explore assumed fraud/review costs; document assumptions and sensitivity rather than claim actual money saved.
- Run the final model and policy on the untouched test period. Report even disappointing results.

**Complete when:** The final report explains both model performance and simulated decision outcomes without further test-driven tuning.

**Suggested commit:** `Add decision policy and final offline evaluation`

### Stage 7 - API and demonstration

**Build:** A FastAPI scoring endpoint, transaction replay, and a small demonstration dashboard.

**Learn:** Model serving, input validation, state handling, and the difference between prediction latency and full-request latency.

**Tasks:**

- Validate incoming records and load a versioned model artifact.
- Maintain historical state consistently with the evaluation pipeline; define how retries and out-of-order transactions are handled.
- Verify that online and offline feature calculations agree.
- Return the score, simulated decision, processing time, and model version.
- Measure end-to-end latency separately from model prediction time, including realistic feature lookup/update costs.
- Demonstrate accepted inputs, errors, limited history, and relevant failure behaviour.
- Choose a dashboard tool when needed; a simple interface is sufficient.

**Complete when:** A local user can replay transactions through the service and inspect consistent decisions. Call it a measured prototype, not a production-ready payment system.

**Suggested commit:** `Add fraud scoring API and transaction replay demo`

### Stage 8 - Reproducibility and project documentation

**Build:** A clean repository another person can understand and reproduce.

**Tasks:**

- Document installation, data preparation, experiments, API startup, and demonstration commands.
- Add a simple architecture diagram, screenshots, and optionally a short demonstration video.
- Run meaningful checks for features, splits, scoring, input handling, and model loading.
- Add automated repository checks only once the implementation and checks exist.
- Add Docker if it solves a real reproducibility need; cloud deployment is optional.
- Write the model/data cards, decision log, measured comparison, and known limitations.
- Draft interview explanations and resume bullets using only completed work and supported measurements.
- Review repository contents and data attribution before making it public.

**Complete when:** The documented workflow works from a clean environment, the limitations are clear, and every claimed result has an identifiable artifact.

**Suggested commit:** `Document reproducibility and project demonstration`

## Intended structure - add as needed

```text
payment-card-fraud-detection/
|-- README.md
|-- AGENTS.md
|-- .gitignore
|-- docs/
|   |-- decisions/             Reasons and trade-offs
|   |-- data-card.md           Data source and limitations
|   |-- evaluation-protocol.md Split, labels, metrics, thresholds
|   `-- results.md             Model comparisons and error analysis
|-- src/                      Data, features, experiments, scoring
|-- tests/                    Meaningful correctness checks
|-- scripts/                  Reproducible commands
|-- data/                     Local generated/downloaded data; ignored
|-- models/                   Local model artifacts; ignored
`-- reports/                  Local raw experiment artifacts; ignored
```

Data preparation, chronological replay, feature/model comparisons, evaluation, prediction/request timing, policy freezing, final assessment, scoring API, durable event state, dashboard, tests, documentation, and the attributed simulator are implemented. Final clean-setup and documentation consolidation remains planned.

## Git and GitHub workflow

- **Save** files frequently while working.
- **Commit** after a coherent change is complete and checked. A large feature can have several commits.
- **Push** at the end of a session or completed milestone to back up commits on GitHub.
- Use commit messages describing the actual change; do not mark a stage completed before its checks pass.
- Review `git status` and staged changes before committing.
- Keep credentials, personal/real payment data, downloaded datasets, and large generated artifacts out of Git.
- Commit small, reviewed result summaries and reproducibility metadata, not unreviewed raw logs.

The repository starts private while we develop it. It can be made public once its contents, attribution, and reproducibility are ready for review.

## Progress checklist

- [x] Create repository and project roadmap.
- [x] Stage 1: Data and project foundations.
- [x] Stage 2: Chronological evaluation.
- [x] Stage 3: Simple baselines and metrics.
- [x] Stage 4: Behavioural features.
- [x] Stage 5: Model comparison and error analysis.
- [x] Stage 6: Decision policy and final offline assessment.
- [x] Stage 7: API and demonstration.
- [ ] Stage 8: Reproducibility and project documentation.

**Next task:** Consolidate clean setup, architecture, artifact restoration, reproducibility commands, model/data documentation, and measured limitations. Preserve policy v1 and the completed final result; do not rerun the final assessment as fresh evidence or change the model using its observed outcomes.
