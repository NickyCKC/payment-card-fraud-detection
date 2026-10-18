# Fixed forest–XGBoost score combinations

Status: all validation decisions frozen, one-time replay complete, and independent reconciliation passed. See [Decision 024](decisions/024-test-fixed-forest-boosting-combinations.md) and the [reviewed aggregate results](score-combination-results.json).

The two fixed combinations use existing daily-relative-phase forest and class-weighted conservative XGBoost scores on the same three chronological windows. Combined later periods contain 251 frauds and 170,635 genuine payments. No simulated label delay is applied.

| Recipe | Fraud caught | Missed fraud | False alarms | Actual FPR | Recall | Precision | F1 | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest reference | 208 | 43 | 101 | 0.05919% | 82.87% | 67.31% | 0.7429 | 0 |
| Equal arithmetic mean | 200 | 51 | 84 | 0.04923% | 79.68% | 70.42% | 0.7477 | 0 |
| Elementwise maximum | 201 | 50 | 115 | 0.06740% | 80.08% | 63.61% | 0.7090 | 0 |
| Validation-selected combination | 200 | 51 | 84 | 0.04923% | 79.68% | 70.42% | 0.7477 | 0 |

Validation selected the mean in every window: both rules captured the same number of validation frauds, and the mean had fewer false alarms. The selected combination catches eight fewer later frauds than the forest. The maximum catches seven fewer while producing 14 more false alarms. Both remain below the 0.1% ceiling in every period, but neither improves the user's primary objective of recall under that ceiling. The mean's slightly higher F1 does not override that objective.

| Period (frauds / genuine) | Forest: caught / false alarms | Mean | Maximum |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 97 / 36 | 98 / 48 |
| 2 (57 / 56,906) | 44 / 20 | 44 / 15 | 44 / 20 |
| 3 (75 / 56,887) | 61 / 33 | 59 / 33 | 59 / 47 |

## Decision and limits

Reject these combinations as replacements for the forest reference. Combining two learners does not automatically improve their ranking. Raw probabilities from class-weighted learners are not established as calibrated or directly comparable. These fixed rules were tested without a weight search; their failure does not reject every possible ensemble or calibrated combination.

The next available model hypothesis is a nonlinear radial-basis-function (RBF) representation: score similarity to training patterns with a smooth distance-based kernel, rather than axis-aligned tree partitions or the previous linear/neural representation. Exact kernel SVC training scales poorly on large samples; [scikit-learn recommends considering approximation](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html). A training-only [Nyström mapping](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_approximation.Nystroem.html) followed by a fixed class-weighted classifier is a bounded candidate experiment. No kernel experiment has been declared or implemented here, and an improvement is only a hypothesis.

These are development replays on repeatedly explored two-day data, with base learners selected using earlier results. They are not independent final tests or evidence of real-world payment performance. No latency benchmark was run for the combinations; executing both base models would require separate latency measurement before any service decision.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.combine_saved_scores freeze
.\.venv\Scripts\python.exe -m scripts.combine_saved_scores evaluate
.\.venv\Scripts\python.exe -m scripts.combine_saved_scores report
```

The first command fixed all six validation thresholds and three rule selections. The second replayed the already observed later scores once; do not restart it against the existing evaluation marker. The third can reconstruct decisions and counts independently and export aggregate results. It verified 12 source vectors, six combined evaluation vectors, and 12 validation/evaluation operating points, including independent scikit-learn confusion matrices. All 145 local tests pass, including four new checks for combination behavior, frozen-threshold transfer, invalid input, and a pooled rate hiding a period breach. Models and combined row-level scores remain ignored. The original service, its frozen policy, and its consumed final assessment are preserved.
