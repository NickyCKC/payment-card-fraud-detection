# Genuine-score budget calibration

Completed October 19, 2026. Neither new calibration policy satisfies the user's 0.1% false-positive budget in all later windows. Both catch three extra frauds but breach the ceiling in two periods and in pooled counts. Retain the original forest thresholds. This is retrospective development on existing scores, with no new model fitting, no new model predictions, and no change to the original service. See [Decision 021](decisions/021-genuine-score-budget-calibration.md) and [reviewed aggregates](genuine-score-calibration-results.json).

## Fixed comparison and interpretation

The original policy maximizes validation recall within 0.1% FPR, then chooses fewer false alarms. The empirical alternative spends as much of the genuine validation budget as ties allow. The guarded alternative uses a binomial order-statistic margin with nominal violation probability 0.05. Both new policies select thresholds from genuine validation scores only; all decisions freeze before replay. The classifier and its original scores are unchanged.

This follows the threshold mechanism described by [Tong, Feng and Li (2018)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/), without claiming its assumptions hold here. The rank is based on the [binomial cumulative distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html). At roughly 28,400 genuine calibration examples per window, the empirical allowance is 28 exceedances and the guarded allowance is 19. Quantized score ties and exact floating-point boundary semantics are checked explicitly.

The formal margin assumes an independently trained, fixed score function and appropriate independent class-0 calibration draws. Our temporal observations can drift or correlate, and the reference model has been selected during repeated development on this dataset. Consequently the nominal 4.03–4.12% binomial tail values are **not a valid 95% future-compliance certificate for this experiment**. Actual later-window outcomes, not that nominal number, decide compliance.

## Observed replay results

| Frozen policy | Fraud caught / 251 | Missed fraud | False alarms / 170,635 genuine | Recall | Precision | Actual FPR | Window breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original primary | 207 | 44 | 94 | 82.47% | 68.77% | 0.05509% | 0 / 3 |
| Empirical genuine budget | 210 | 41 | 289 | 83.67% | 42.08% | 0.16937% | 2 / 3 |
| NP-inspired guarded budget | 210 | 41 | 227 | 83.67% | 48.05% | 0.13303% | 2 / 3 |

| Window | Original caught / false alarms / FPR | Empirical budget | Guarded budget |
| --- | --- | --- | --- |
| 1 | 103 / 39 / 0.06861% | 105 / 190 / **0.33426%** | 105 / 151 / **0.26565%** |
| 2 | 44 / 21 / 0.03690% | 44 / 26 / 0.04569% | 44 / 19 / 0.03339% |
| 3 | 60 / 34 / 0.05977% | 61 / 73 / **0.12832%** | 61 / 57 / **0.10020%** |

Both alternatives add three fraud detections, but with 195 or 133 extra false alarms respectively. Neither is an eligible improvement under the confirmed 0.1% limit. The guarded Window 3 excess is small, but the Window 1 failure is material. A nominal safety margin does not erase an observed breach. Repeated threshold lowering does not solve the remaining misses.

## Verification and next action

The original 207/94 confusion counts were reproduced exactly. All nine replayed operating points were independently audited from preserved score vectors; source row identities and hashes matched, and original source metadata was unchanged. Five new tests cover rank indexing, ties, float32-to-float64 zero boundaries, an independent binomial-tail sum, and insufficient calibration sample size. The full 133-test suite passed. No fitted classifier or original v1 artifact changed, and the consumed final assessment was not rerun.

Keep the original leaf-5 forest operating points. The next controlled model test should isolate **absolute time representation in the forest itself**: compare omitting the dataset-start clock and replacing it with a bounded 24-hour sine/cosine phase, without changing class weighting or forest capacity. Earlier linear/neural bundles changed the learner and amount transform simultaneously, so they did not isolate this effect. A periodic phase would be relative to dataset start, not a verified local hour-of-day. These are hypotheses, not implemented improvements; any further result remains development evidence on this explored two-day dataset. The full objective remains active.

## Reproduce

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m scripts.calibrate_genuine_scores freeze
.\.venv\Scripts\python.exe -m scripts.calibrate_genuine_scores evaluate
```

The first command uses validation genuine scores only and freezes all decisions. The second replays saved later scores under unchanged frozen thresholds, independently recounts confusion/rate metrics, and writes aggregate evidence. Local runtime files stay ignored under `reports/genuine-score-calibration/`. Evaluation replay is guarded against repetition. The nominal probability margin is conditional on assumptions that are not established for this temporal, repeatedly explored dataset; no future FPR guarantee is claimed.
