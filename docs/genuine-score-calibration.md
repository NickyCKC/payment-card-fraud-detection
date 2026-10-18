# Genuine-score budget calibration

Status: policies fixed and implementation prepared; calibration and evaluation replay pending. Compare the saved leaf-5 forest's original thresholds with an empirical genuine-score budget and an NP-inspired guarded budget. This is retrospective development on existing scores, with no new model fitting, no new model predictions, and no change to the original service. See [Decision 021](decisions/021-genuine-score-budget-calibration.md).

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.calibrate_genuine_scores freeze
.\.venv\Scripts\python.exe -m scripts.calibrate_genuine_scores evaluate
```

The first command uses validation genuine scores only and freezes all decisions. The second replays saved later scores under unchanged frozen thresholds, independently recounts confusion/rate metrics, and writes aggregate evidence. Local runtime files stay ignored under `reports/genuine-score-calibration/`. Evaluation replay is guarded against repetition. The nominal probability margin is conditional on assumptions that are not established for this temporal, repeatedly explored dataset; no future FPR guarantee is claimed.
