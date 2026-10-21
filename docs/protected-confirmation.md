# Protected forest confirmation and CatBoost rescue

Status: protocol and implementation prepared; real-score freeze/replay pending. See [Decision 032](decisions/032-protect-strong-forest-alerts-before-confirmation.md).

Keep the forest's strongest validation-supported alerts regardless of CatBoost. Confirm the remaining forest alerts with CatBoost and allow stronger CatBoost scores to rescue forest non-alerts. The protected branch has no validation false alarms by construction, but can have false alarms in later periods. All cutoffs are selected on validation, with the full genuine validation population used for each policy's budget.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.replay_protected_confirmation freeze
.\.venv\Scripts\python.exe -m scripts.replay_protected_confirmation evaluate
.\.venv\Scripts\python.exe -m scripts.replay_protected_confirmation report
```

All nine policies freeze before the one-time later replay. Expected successful stages print that policies are frozen, replay is complete and the reconciled aggregate counts. Do not repeat evaluation after its marker exists. Source models/scores remain unchanged; no new training or original final assessment is performed.
