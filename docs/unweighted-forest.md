# Unweighted forest on original training rows

Status: six fits, one-time frozen-threshold evaluation and independent reconciliation complete. See [Decision 035](decisions/035-isolate-unweighted-forest-training.md).

Across the identical 251 frauds and 170,635 genuine payments:

| Recipe | Fraud caught | Missed fraud | False alarms | Recall | Actual FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced reference, leaf 5 | 208 | 43 | 101 | 82.87% | 0.05919% | 0 |
| Unweighted, leaf 1 | 209 | 42 | 235 | 83.27% | 0.13772% | 1 |
| Unweighted, leaf 5 | 207 | 44 | 267 | 82.47% | 0.15647% | 1 |

| Period (frauds / genuine) | Balanced reference: caught / false alarms | Unweighted leaf 1 | Unweighted leaf 5 |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 107 / 193 | 106 / 226 |
| 2 (57 / 56,906) | 44 / 20 | 43 / 19 | 43 / 20 |
| 3 (75 / 56,887) | 61 / 33 | 59 / 23 | 58 / 21 |

Reject both as replacements. Removing weighting at leaf 5 loses one fraud capture and adds 166 false alarms overall. Leaf 1 gains one capture but adds 134 false alarms. Period 1 FPR reaches 0.33954% and 0.39759%, over the 0.1% ceiling. The third-period validation reduction to seven false alarms for unweighted leaf 5 does not establish later improvement: that period loses three captures versus the reference, while the first period fails badly. The prior 75% forest / 25% CatBoost blend still offers 209 / 103 with no period breach, while its validation-only selector retains the reference.

The [reviewed results](unweighted-forest-results.json) reconcile 12 new and six reference score vectors and independently check 153 operating points. All 188 local tests pass; both retained frozen policies verify. No original final assessment or new independent evaluation is claimed. These development periods have been repeatedly explored.

![Frozen-threshold recall, false alarms and diagnostic full-recall costs](unweighted-forest.png)

## Diagnostic and next hypothesis

A read-only inspection of the saved first-window models gives total training impurity importance for the two phase columns of 0.007635 (balanced reference), 0.027242 (unweighted leaf 1) and 0.019301 (unweighted leaf 5). Their proportions of all tree splits are similar, about 5.6%; the importance difference concerns weighted impurity reduction, not more frequent use alone. These are training diagnostics, are biased as feature importance measures and do not prove phase causes later errors. No later labels are used to compute them.

A separate, predeclared removal of phase from the unweighted forest could test this interaction. The balanced no-time forest already records 207 captures / 89 false alarms, so the unweighted/no-time interaction has a matched comparator. That experiment is not implemented or measured here; it must freeze fresh training fits and validation thresholds before replay, without changing these results.

Train ordinary random forests without class weighting, at minimum leaf sizes 1 and 5. Keep the original training rows, ordinary bootstrap sampling, 300 trees, square-root split rule, seed 42 and 31 daily-phase inputs. The leaf-5 reference comparison isolates weighting; leaf 1 changes smoothing too. No SMOTE, undersampling or simulated label delay is used.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_unweighted_forest fit
.\.venv\Scripts\python.exe -m scripts.run_unweighted_forest evaluate
.\.venv\Scripts\python.exe -m scripts.run_unweighted_forest report
```

Fitting prints each training-only fit and validation result before freezing all thresholds. Incomplete fitting can resume from verified checkpoints before a complete freeze. Do not repeat evaluation after its one-time marker. Reporting checks score vectors and independently verifies metrics, then writes reviewed aggregate results and a chart. Runtime data, models, raw scores and logs stay ignored under reports/unweighted-forest. The original final assessment, service and retained candidate remain unchanged.
