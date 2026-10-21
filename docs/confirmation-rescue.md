# Forest confirmation and CatBoost rescue

Status: all nine validation rules frozen, later decisions replayed once and independently reconciled. See [Decision 031](decisions/031-freeze-confirmation-and-rescue-gates.md).

Across the same 251 frauds and 170,635 genuine payments:

| Policy | Fraud caught | Missed fraud | False alarms | Recall | Actual FPR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 208 | 43 | 101 | 82.87% | 0.05919% |
| Half calibration budget | 202 | 49 | 79 | 80.48% | 0.04630% |
| Full calibration budget | 205 | 46 | 83 | 81.67% | 0.04864% |
| Validation dominance | 205 | 46 | 83 | 81.67% | 0.04864% |

| Period (frauds / genuine) | Reference: caught / false alarms | Half budget | Full budget / validation dominance |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 103 / 47 | 103 / 47 |
| 2 (57 / 56,906) | 44 / 20 | 40 / 11 | 43 / 15 |
| 3 (75 / 56,887) | 61 / 33 | 59 / 21 | 59 / 21 |

No policy breaches 0.1% FPR in any period. The full-budget rule removes 18 false alarms but loses three fraud captures; it does not improve both measures. Requiring improvement over the reference on validation produces the same later decisions here and does not guarantee later improvement. Every validation-dominance window selected a gated rule rather than its baseline fallback.

The [reviewed results](confirmation-rescue-results.json) verify 12 source score vectors, reconstruct all nine validation rules, reconcile nine later decision arrays and check 18 validation/later confusion counts independently. No model was retrained. The reference remains preferred for capture within the ceiling. These results use previously explored development periods, not independent new evidence.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.replay_confirmation_rescue freeze
.\.venv\Scripts\python.exe -m scripts.replay_confirmation_rescue evaluate
.\.venv\Scripts\python.exe -m scripts.replay_confirmation_rescue report
```

The exact search uses validation labels only. Forest-positive cases need CatBoost confirmation; forest-negative cases need a higher CatBoost rescue threshold. The three variants use a half false-alarm calibration budget, the full budget, or validation dominance with an exact baseline fallback. All policies freeze before one-time later replay. This uses saved scores from previously observed development data; it is not new independent validation. No source model, original service or frozen assessment is changed.
