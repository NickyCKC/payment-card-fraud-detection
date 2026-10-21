# Protected forest confirmation and CatBoost rescue

Status: all nine validation rules frozen, later replay complete and independently reconciled. See [Decision 032](decisions/032-protect-strong-forest-alerts-before-confirmation.md).

| Policy | Fraud caught / 251 | Missed fraud | False alarms / 170,635 | Actual FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 208 | 43 | 101 | 0.05919% | 0 |
| Protected half budget | 202 | 49 | 79 | 0.04630% | 0 |
| Protected full budget | 205 | 46 | 83 | 0.04864% | 0 |
| Protected validation dominance | 205 | 46 | 83 | 0.04864% | 0 |

Every policy produces exactly the same later flags as its corresponding unprotected rule. Protection therefore recovers no additional fraud and removes no additional false alarms on these periods. The validation protection thresholds are 0.3372538717788014, 0.9863458345877821 and 0.5644980646006676, covering 28, 20 and 26 validation frauds respectively with zero validation genuine alerts. That branch adds no later decisions beyond the corresponding unprotected rules; zero validation false alarms does not establish a later guarantee. Every policy disables rescue (no finite rescue cutoff) because adding a rescue branch does not improve the validation search objective with the chosen tie-breaks.

The [reviewed results](protected-confirmation-results.json) check 12 source vectors, reconstruct nine validation rules, reconcile nine saved later decision arrays and independently check 18 confusion counts. No new model fits are performed. This is another capture/false-alarm tradeoff, not joint improvement over 208/101.

Keep the forest's strongest validation-supported alerts regardless of CatBoost. Confirm the remaining forest alerts with CatBoost and allow stronger CatBoost scores to rescue forest non-alerts. The protected branch has no validation false alarms by construction, but can have false alarms in later periods. All cutoffs are selected on validation, with the full genuine validation population used for each policy's budget.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.replay_protected_confirmation freeze
.\.venv\Scripts\python.exe -m scripts.replay_protected_confirmation evaluate
.\.venv\Scripts\python.exe -m scripts.replay_protected_confirmation report
```

All nine policies freeze before the one-time later replay. Expected successful stages print that policies are frozen, replay is complete and the reconciled aggregate counts. Do not repeat evaluation after its marker exists. Source models/scores remain unchanged; no new training or original final assessment is performed.
