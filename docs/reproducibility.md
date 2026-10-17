# Reproducibility and artifact restoration

Use Windows x64 and Python **3.13.14**, matching the frozen environment. This guide separates restoring the assessed policy from rerunning development experiments. It never requires another final-test assessment.

## Preserve the original artifact bundle

In the working repository containing the original model and completed assessment:

```powershell
.\.venv\Scripts\python.exe -m scripts.artifact_bundle export models\exports\policy-v1.zip
```

Export refuses an existing output file. An exported bundle is already stored at that location in this workspace. Keep a backup outside the working checkout before moving or deleting it. The ZIP remains ignored and is not uploaded or published automatically.

It contains exactly four files: the original frozen model, generated split manifest, completed final-attempt marker, and original final-results record. It excludes transaction data, user/service databases, event history, credentials, and row-level predictions. Metadata and payload checksums bind restoration to the committed policy and recorded assessment.

## Clean checkout and environment

Obtain a fresh checkout of this private repository and separately make the retained ZIP available. From the checkout in PowerShell:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-api.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m scripts.artifact_bundle restore C:\path\to\policy-v1.zip
.\.venv\Scripts\python.exe -m scripts.check_project
```

Replace the example bundle path with its actual retained location. Expected results: no broken requirements, successful policy verification, and all tests passing. Restore rejects unexpected ZIP paths, changed artifacts, the wrong policy/environment, or differing existing local files. Identical existing files are accepted. It writes only the four allowlisted relative destinations and does not call the model's prediction method.

The service needs the original model and manifest, but does not require the transaction CSVs to score new simulated inputs. The bundle also carries the completed-assessment marker, so ordinary final-evaluator invocation remains blocked after restoration.

If the original model/bundle is lost, the repository still contains the result and source, but cannot prove a newly trained binary is the same historical artifact. Develop a new version with a new evaluation record; do not overwrite policy v1 or present the observed final period as a fresh test.

## Start the restored service

```powershell
$env:FRAUD_DB_PATH = 'data/service/state.sqlite'
.\.venv\Scripts\python.exe -m uvicorn service.api:app --host 127.0.0.1 --port 8765 --workers 1 --no-access-log
```

Open `http://127.0.0.1:8765/`. Keep one process per database and one worker. Another terminal can run:

```powershell
.\.venv\Scripts\python.exe -m scripts.demo_replay --url http://127.0.0.1:8765 --groups 240
```

Replay requires an empty service database; use a new database path for another demo. Restarting with the same database instead restores that existing event history. See [the service guide](scoring-api.md) for payloads, time rules, retries, and measured latency.

## Reproduce data and development experiments

These commands regenerate synthetic data and train/score only development partitions. Run in a clean checkout or use separate output directories to preserve original local reports:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_data.py
.\.venv\Scripts\python.exe scripts\prepare_splits.py
.\.venv\Scripts\python.exe scripts\run_baselines.py
.\.venv\Scripts\python.exe scripts\run_history_experiments.py
.\.venv\Scripts\python.exe scripts\compare_models.py
.\.venv\Scripts\python.exe -m scripts.check_project
```

Expected raw CSV SHA-256: `af58454048662ae1f727c890bc88b81fedceadbb8caacdb3992aceba81109c8a`. Expect 113,798 records and 2,454 fraud labels. The regenerated split manifest must still satisfy the frozen fingerprint. Development result JSONs and score hashes can be compared with the reviewed JSONs in `docs/`; prediction latency is variable and is not expected to repeat bit-for-bit.

Rebuilding development candidates does not replace `models/policy_v1/model.joblib`. Do not run `freeze_policy.py` or `evaluate_final.py` as setup steps: their historical freeze and final assessment are already complete.

## Automated checks

`scripts.check_project` verifies local documentation links, pinned simulator source, generated-artifact Git exclusions, frozen fingerprints, and all unit/integration tests. It does not call the completed final evaluator. A portable mode runs checks without local runtime artifacts:

```powershell
.\.venv\Scripts\python.exe -m scripts.check_project --portable
```

Portable mode explicitly excludes service integration tests, which require the original model and manifest. The manual GitHub Actions workflow runs this artifact-independent mode on Windows with pinned dependencies; it does not upload models, run experiments, or access final records. Full checks are performed locally after bundle restoration. Workflow presence is not a claim that a hosted run has succeeded.

## Verification record

Stage 8 clean-checkout/environment verification is in progress. Its completed command outcomes will be recorded separately in `docs/reproducibility-results.json` after execution. Earlier stage reports remain the evidence for original model selection and final evaluation.

## Scope and remaining limits

Windows/Python versions and local model artifacts are part of the verified setup. Linux, Docker, cloud deployment, throughput, and production operations are not verified. Docker is omitted because a container cannot replace the missing original artifact and would add another untested environment. The repository remains private.

The [architecture](architecture.md), [data card](data-card.md), [model card](model-card.md), and [interview notes](interview-notes.md) provide the reasoning and evidence. Dashboard browser screenshots remain unavailable because no browser automation surface was enabled; HTTP delivery, JavaScript parsing, and endpoint behavior were checked without claiming visual inspection.
