# Votes over independently calibrated seed blends

Later application update: the [ensemble guide](ensemble-serving.md) now documents a retained last-window artifact, local API/dashboard, bundle restoration and measured HTTP latency. Its own last-window evaluation is kept separate from pooled recipe outcomes below. No production deployment or actual fresh-data assessment is claimed.

Status: all member cutoffs and policy choices frozen, one-time replay complete and independently reconciled. The fixed unanimous policy achieves an observed joint improvement. See [Decision 038](decisions/038-vote-on-independently-calibrated-seed-blends.md).

Across the identical 251 frauds and 170,635 genuine payments:

| Policy | Fraud caught | Missed fraud | False alarms | Recall | Actual FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest reference | 208 | 43 | 101 | 82.87% | 0.05919% | 0 |
| Majority, at least two votes | 209 | 42 | 125 | 83.27% | 0.07326% | 0 |
| Unanimous, all three votes | 209 | 42 | 98 | 83.27% | 0.05743% | 0 |
| Per-window validation selection | 209 | 42 | 103 | 83.27% | 0.06036% | 0 |

Unanimity adds one fraud capture and removes three false alarms overall compared with the reference. It also keeps the prior single-blend recipe's 209 captures with five fewer false alarms. The [paired audit](joint-gain-audit-results.json) confirms no original fraud capture is lost: one new fraud is caught, seven original false alarms are removed and four new false alarms appear. This is a small observed development gain, not evidence of statistical significance or future generalization.

| Period (frauds / genuine) | Reference: caught / false alarms | Majority | Unanimous | Unanimous FPR |
| --- | ---: | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 104 / 55 | 104 / 50 | 0.08796% |
| 2 (57 / 56,906) | 44 / 20 | 44 / 17 | 44 / 15 | 0.02636% |
| 3 (75 / 56,887) | 61 / 33 | 61 / 53 | 61 / 33 | 0.05801% |

Improvement is pooled, not a reduction in false alarms in every period: Period 1 adds two, Period 2 removes five and Period 3 is unchanged. Every period satisfies the 0.1% ceiling. Validation selects unanimity in Periods 1 and 3, but the reference in Period 2, yielding 209 / 103. Do not attribute the fixed unanimous policy's 209 / 98 to that adaptive selector. The fixed rule and member calibration were declared before this replay, but choosing it after this development comparison is still model selection on repeatedly explored data.

The member cutoffs are frozen in seed order 42, 7, 19:

| Period | Seed 42 | Seed 7 | Seed 19 |
| --- | ---: | ---: | ---: |
| 1 | 0.18864060210092293 | 0.17151698030258045 | 0.18161705416549676 |
| 2 | 0.34071031770654975 | 0.343330660133132 | 0.3612972731013094 |
| 3 | 0.1871626456734157 | 0.15282311310851707 | 0.1547037041944468 |

The [reviewed results](seed-blend-votes-results.json) verify 24 source vectors, reconstruct all nine saved later vote vectors, reconstruct member calibration and independently check 18 policy operating points. The separate [completion audit](joint-improvement-completion.md) checks the requested joint outcome and its limits. All 194 tests pass. This recipe uses three forest models and one CatBoost model per window; its combined serving latency has not been measured, and no new service or retained bundle is deployed.

Each forest seed receives 75% weight with 25% CatBoost and its own validation-calibrated cutoff under 0.1% FPR. Majority requires at least two member alerts; unanimity requires all three. These fixed vote counts are decision rules, not model probabilities. The unchanged forest is an eligible control; validation selection rejects ceiling breaches and prefers more captures, fewer false alarms and fixed order.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.vote_seed_blends freeze
.\.venv\Scripts\python.exe -m scripts.vote_seed_blends evaluate
.\.venv\Scripts\python.exe -m scripts.vote_seed_blends report
```

Successful stages freeze all nine member cutoffs, nine policy points and three selections, complete one-time replay and independently reconcile saved vote vectors. Do not repeat evaluation after its marker. No new fits, base-model predictions, simulated delay or original final assessment occur. Source models, saved scores, service and retained candidate remain unchanged.
