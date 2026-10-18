# Exact records and neighbouring training patterns

Completed October 19, 2026 using the saved leaf-5 forest predictions. No fraud classifier or operating threshold was changed. See [Decision 019](decisions/019-exact-and-nearby-feature-patterns.md) and [reviewed aggregates](feature-pattern-audit-results.json).

## Exact patterns

| View | Unique patterns | Repeated patterns | Rows beyond first occurrence | Opposite-label patterns |
| --- | ---: | ---: | ---: | ---: |
| All 30 original inputs | 283,726 | 773 | 1,081 | 0 |
| 29 inputs, excluding elapsed `Time` | 275,663 | 5,149 | 9,144 | 0 |

No identical input group in either view contains both genuine and fraud labels. There is no observed exact-label-conflict explanation for the misses. This does not prove that unseen payments are separable or that every fraud can be caught at the requested 0.1% FPR.

## Neighbours from the past only

Use the 28 anonymous PCA components and `Amount`, excluding absolute elapsed `Time` for this pattern-distance diagnostic. Fit a separate standard scaler on each training period, then find the nearest earlier training example from each class for every evaluation fraud. Evaluation records and outcomes never fit the transform. The original reference model still uses all 30 inputs; this is not a replacement feature pipeline or a new nearest-neighbour prediction rule.

| Reference cohort | Fraud cases | Closer to earlier fraud | Closer to earlier genuine | Distance ties | Median fraud/genuine distance ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Caught | 207 | 180 | 27 | 0 | 0.737 |
| Missed | 44 | 2 | 42 | 0 | 1.648 |

| Window | Caught: closer to fraud / genuine | Missed: closer to fraud / genuine |
| --- | ---: | ---: |
| 1 | 86 / 17 | 1 / 15 |
| 2 | 40 / 4 | 0 / 13 |
| 3 | 54 / 6 | 1 / 14 |

A ratio above 1 means the nearest earlier fraud is farther away than the nearest earlier genuine transaction. Ratios are computed per case, then summarized by their median; they are not ratios of cohort medians. No evaluation fraud exactly matches a training pattern in this 29-input view.

This suggests that many misses lie in regions with nearby genuine examples under the selected metric. It does not show that fraud cannot be distinguished: there are hundreds of genuine examples per fraud in training, and sample density alone favours closer genuine neighbours. Different metrics or supervised representations can change the geometry. No raw class probability, statistical significance, loss bound, or causal business reason is inferred from these distances.

## Next test and reproducibility

Test a scaled linear and nonlinear representation instead of adding another near-identical tree. Drop absolute elapsed `Time`, use `log1p(Amount)` to compress the long tail, and fit normalization only on training. A balanced logistic model provides a simple baseline; a small balanced neural model tests joint nonlinear patterns. Both must use the same chronological windows and validation threshold rules. These choices are hypotheses informed by explored data, not proven improvements.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.audit_feature_patterns
```

The command verifies the saved reference experiment, checks source metadata before and after the audit, and exports aggregates to `docs/`. The 251 case-level neighbour records remain only in ignored `reports/feature-pattern-audit/fraud_neighbors.csv`. Training row/transform fingerprints and feature names are in the aggregate JSON. Four tests cover exact feature conflicts, target exclusion, training-only scaling, neighbour row alignment, distance ties/empty cohorts, and invalid labels. The original service and previous evaluations remain unchanged.
