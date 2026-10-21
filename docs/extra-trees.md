# Extra-randomized trees comparison

Status: six fits and frozen-threshold evaluation complete; independent reconciliation is recorded in the reviewed evidence. See [Decision 034](decisions/034-test-extra-randomized-trees.md).

Across the same 251 frauds and 170,635 genuine payments:

| Recipe | Fraud caught | Missed fraud | False alarms | Recall | Actual FPR | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference forest | 208 | 43 | 101 | 82.87% | 0.05919% | 0 |
| Extra Trees, leaf 1 | 206 | 45 | 145 | 82.07% | 0.08498% | 1 |
| Extra Trees, leaf 5 | 204 | 47 | 117 | 81.27% | 0.06857% | 1 |

| Period (frauds / genuine) | Reference: caught / false alarms | Extra Trees leaf 1 | Extra Trees leaf 5 |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 102 / 83 | 101 / 62 |
| 2 (57 / 56,906) | 44 / 20 | 44 / 17 | 43 / 18 |
| 3 (75 / 56,887) | 61 / 33 | 60 / 45 | 60 / 37 |

Reject both as replacements. Each catches fewer frauds and adds false alarms overall. Period 1 false-positive rates are 0.14602% and 0.10907%, breaching the 0.1% ceiling even though the pooled rates pass. The prior fixed 75% forest / 25% CatBoost blend still has the most measured capture among eligible fixed recipes at 209 / 103, while its validation-selected comparison retains the original forest at 208 / 101. No joint capture/false-alarm improvement is established.

This comparison changes learner and bootstrap sampling together; it does not prove that randomized thresholds alone cause the result. The data remains repeatedly explored development evidence, not a fresh final assessment or a production forecast.

The [reviewed results](extra-trees-results.json) reconcile 12 new and six reference score vectors, with 153 operating points independently checked. Six new models and their validation thresholds were frozen before later predictions. All 186 local tests pass, and both retained frozen policies verify. The original final evaluator was not invoked.

![Recall, actual false-positive rates and full-recall diagnostics](extra-trees.png)

Two Extra Trees recipes use minimum leaf sizes 1 and 5, the same 31 daily-phase inputs and all original training rows without bootstrap sampling. Keep the reference's 300 trees, balanced weights, square-root feature rule and seed 42. Six models use the existing three expanding chronological windows. This tests a different tree learner and sampling recipe, not a pure isolated threshold-randomization effect.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_extra_trees fit
.\.venv\Scripts\python.exe -m scripts.run_extra_trees evaluate
.\.venv\Scripts\python.exe -m scripts.run_extra_trees report
```

Fitting prints each training-only fit and its validation results, then freezes every threshold. An interrupted fit can resume only from verified checkpoints before the complete freeze. Evaluation is one-time: do not restart after its marker. Reporting checks saved score vectors and independent metrics before producing reviewed aggregate JSON and a comparison chart. Runtime data, models and raw scores remain ignored under reports/extra-trees. No original final evaluator, service or retained candidate is changed.
