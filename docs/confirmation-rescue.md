# Forest confirmation and CatBoost rescue

Status: fixed three-policy protocol and implementation prepared; validation freeze and later replay pending. See [Decision 031](decisions/031-freeze-confirmation-and-rescue-gates.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.replay_confirmation_rescue freeze
.\.venv\Scripts\python.exe -m scripts.replay_confirmation_rescue evaluate
.\.venv\Scripts\python.exe -m scripts.replay_confirmation_rescue report
```

The exact search uses validation labels only. Forest-positive cases need CatBoost confirmation; forest-negative cases need a higher CatBoost rescue threshold. The three variants use a half false-alarm calibration budget, the full budget, or validation dominance with an exact baseline fallback. All policies freeze before one-time later replay. This uses saved scores from previously observed development data; it is not new independent validation. No source model, original service or frozen assessment is changed.
