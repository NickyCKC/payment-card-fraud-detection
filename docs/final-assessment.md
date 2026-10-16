# Stage 6: Frozen policy and final assessment

Completed on October 16, 2026. Policy v1 was committed before final-test access in commit `66503fa73b1a79c477dd43016b9323dccec8a16e`. This report preserves the one-time result on synthetic records.

## Frozen decision policy

- Model: the existing 100-iteration histogram gradient-boosting model selected in Stage 5; no refitting.
- Inputs: the same ordered 12 amount/time/customer/terminal features, with the same history windows and seven-day label delay.
- Action: `review` if the score is at least `0.8649648578340251`; otherwise `approve`.
- Meaning: simulated actions and an uncalibrated ranking score. No real payment is blocked and no calibrated probability or monetary savings are claimed.

`configs/policy_v1.json` records the exact threshold, feature order, model settings, runtime versions, validation reference, and model/code/configuration fingerprints. Model binary: ignored local `models/policy_v1/model.joblib`. Preserve it for verification and serving; it is not stored in Git.

Policy SHA-256: `33c022156e98588972619a8b4abaa1cee285c39a0bba6e88ff3ed22252020ffa`.

Model SHA-256: `295b6a10df47cf4245e935bd5847c2e41ff72cdf476f1fdf61577993f6d2e43e`.

## Final-period results

The final period is February 22 through March 1, 2026. It contains 15,119 transactions: 375 frauds and 14,744 genuine payments. Outcomes are assessed retrospectively as of March 9, when all period labels are mature under the seven-day assumption.

| Measurement | Result |
| --- | ---: |
| Fraud caught and sent to review | 268 |
| Fraud missed and approved | 107 |
| Genuine payments sent to review | 174 |
| Genuine payments approved | 14,570 |
| Recall | 71.47% |
| Precision | 60.63% |
| False-positive rate | **1.18%** |
| Total sent to review | 442 (2.92% of all payments) |
| Total approved | 14,677 |
| Average precision | 0.701560 |

**The final false-positive rate exceeded the 1% validation target.** The threshold was preserved rather than changed to make this final period meet the target. A validation-selected limit does not guarantee the same rate on later transactions.

## Validation and final comparison

| Metric | Validation | Final test |
| --- | ---: | ---: |
| Fraud cases | 710 | 375 |
| Recall | 61.41% | 71.47% |
| Precision | 61.24% | 60.63% |
| False-positive rate | 0.9972% | 1.1801% |
| Review fraction | 2.51% | 2.92% |
| Average precision | 0.612316 | 0.701560 |

The model and policy were unchanged, so the difference describes performance across time periods rather than further training. We have not established why recall increased. The final period has only eight synthetic days and should not be treated as evidence of stable real-payment performance.

Approximate Wilson 95% intervals are 66.70%-75.80% for recall, 56.01%-65.08% for precision, and 1.02%-1.37% for false-positive rate. These assume independent binomial observations; shared histories and time dependence limit that interpretation. No cross-period significance claim is made.

## Descriptive error observations

- Of 158 frauds with amounts at least 150 simulator units, 153 were caught; five were missed.
- Of 101 frauds from 50 to below 150 units, 48 were caught; 53 were missed.
- Of 116 frauds below 50 units, 67 were caught; 49 were missed.
- Terminals without mature history account for only two frauds, and customers without recent history account for one. Their group rates have too few cases for reliable conclusions.

These summaries describe the completed assessment. They were not used to change features, model settings, threshold, or selection. Full descriptive summaries are in `docs/final-errors.json`.

## Integrity and verification

Before final access, 49 tests passed using synthetic temporary examples for the new assessment tests. The freeze verified the saved model against recorded validation predictions and metrics. The policy and assessment code were committed and pushed before the final command ran.

The assessment verified the frozen code, configurations, model, dependency versions, split hashes, partition assignments, and label-availability rules. Replay included the waiting period and all prior observations. Mature labels from earlier test transactions could update predefined history, as the protocol specified; no model or threshold was refitted.

After assessment, the model and policy fingerprints remained unchanged. Recounting saved prediction rows reproduced every reported confusion count and rate without rescoring the model. The exclusive local attempt marker records completion and prevents normal repeated execution in this checkout.

## Files and commands

- Tracked policy: `configs/policy_v1.json`.
- Tracked results: `docs/final-results.json` and `docs/final-errors.json`.
- Local row-level scores, examples, completion marker, and original outputs: `reports/final_assessment/` (ignored).
- Decision reasoning: [decision 006](decisions/006-frozen-policy-and-final-assessment.md).

Verify the frozen artifacts without opening test rows or producing new predictions:

```powershell
.\.venv\Scripts\python.exe -c "from scripts.decision_policy import verify_policy; verify_policy(); print('Policy verified')"
```

The completed commands were `scripts/freeze_policy.py` followed, after committing, by `scripts/evaluate_final.py`. They are milestone commands, not routine startup commands. Freeze refuses an existing policy, and assessment refuses an existing local attempt marker. Reading the saved report is the normal way to inspect this result. A new checkout does not carry ignored model/marker files; retain the original artifacts and use the committed result as the record of the consumed test.

Future API and demonstration work must serve the frozen policy consistently. A future revised model needs a new honest evaluation protocol; this final period is already observed and cannot be presented as a fresh untouched test.
