# Ranking headroom at the 0.1% false-alarm ceiling

Status: complete. See [Decision 023](decisions/023-measure-ranking-headroom-before-more-fits.md) and the [reviewed aggregate results](ranking-headroom-results.json).

This diagnostic asks how many frauds each fixed scoring model could catch if we knew the later outcomes. **Hindsight columns use evaluation labels and are not eligible policies.** They are empirical ceilings for the saved scores and complete tied-score groups on these particular rows, not ceilings for all possible models or future data.

All rows cover the same three disjoint later periods: 251 frauds and 170,635 genuine payments. Each hindsight threshold obeys 0.1% FPR separately in each period. Frozen policies whose FPR breaches in any period remain ineligible, even when their pooled rate is below 0.1%.

| Model | Frozen: fraud caught / false alarms | Frozen period breaches | Hindsight: fraud caught / false alarms |
| --- | ---: | ---: | ---: |
| Histogram gradient boosting | 203 / 126 | 1 | 206 / 102 |
| Weighted forest, leaf 1 | 207 / 98 | 0 | 209 / 121 |
| SMOTE forest | 202 / 112 | 0 | 205 / 112 |
| Weighted forest, leaf 5 | 207 / 94 | 0 | 210 / 123 |
| Weighted forest, leaf 20 | 207 / 106 | 0 | 208 / 106 |
| Conservative XGBoost, unweighted | 199 / 81 | 0 | 202 / 112 |
| Conservative XGBoost, weighted | 201 / 115 | 0 | 207 / 139 |
| Depth-6 XGBoost, unweighted | 195 / 79 | 0 | 202 / 121 |
| Depth-6 XGBoost, weighted | 195 / 79 | 0 | 207 / 125 |
| Scaled logistic regression | 176 / 126 | 1 | 189 / 159 |
| Scaled neural network | 170 / 86 | 1 | 189 / 146 |
| Forest without time | 207 / 89 | 0 | 211 / 117 |
| Forest with daily relative phase | 208 / 101 | 0 | 210 / 113 |

The strongest observed eligible frozen recipe remains the daily-relative-phase forest: **208/251 frauds caught (82.87% recall), 43 misses, and 101/170,635 false alarms (0.05919% FPR)**. Its hindsight ceiling catches 210, so changing its threshold can add at most two captures on these rows under this budget. The no-time forest has the highest hindsight ceiling, 211/251 (84.06% recall), versus its frozen 207. These hindsight counts are not a validated performance improvement.

The maximum hindsight recall across all 13 existing fixed scoring recipes is only 84.06%. Threshold changes alone cannot make any of them catch all frauds on these periods at the required FPR. This does not prove that a different learner, representation, or combination cannot improve ranking.

## Next decision

Test a small fixed score-combination hypothesis: combine the daily-phase forest with weighted conservative XGBoost. These are different learners whose errors might be complementary; lower individual XGBoost recall does not establish whether this is true. Predeclare equal-weight arithmetic mean and maximum probability scores, with no weight search. Freeze all six validation thresholds before any new evaluation combinations. Use validation alone to choose thresholds, reject any period above 0.1%, and compare to the preserved forest. Raw scores are not calibrated probabilities; the combination is a new ranker whose value must be measured. This experiment is planned, not implemented here.

## Verification and commands

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_ranking_headroom
.\.venv\Scripts\python.exe -m scripts.check_project
```

The audit checked all original model/checkpoint/score identities and 39 evaluation vectors. Each ceiling independently matched ROC threshold enumeration and a scikit-learn confusion matrix. Four new tests cover exhaustive threshold comparison, indivisible mixed-label ties, rank/order invariance, and invalid inputs. All 141 local tests pass. No new fits, predictions, service changes, or original-final evaluations were performed. Source result fingerprints are recorded; row-level outputs remain outside Git. These repeatedly explored two-day data do not provide independent longer-period confirmation.
