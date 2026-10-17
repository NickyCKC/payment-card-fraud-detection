# Model card: frozen policy v1

## Purpose and scope

Score synthetic payment-card transactions and assign simulated approve/review actions. The model is intended for the local card-fraud detection demonstration and controlled experiments. It is not integrated with a payment network and does not establish real-payment fraud performance.

## Model and training

Histogram gradient boosting, 100 iterations, at most 15 leaves per tree, minimum 30 training samples per leaf, learning rate 0.1, L2 regularization 1, balanced training class weights, random seed 42, and early stopping disabled.

Training uses 43,617 mature-label transactions, including 702 frauds, from the beginning of the simulation. Validation uses 28,388 later transactions, including 710 frauds. The pre-fit pending period contributes observable history without supplying immature training labels. There is no fitting on validation, waiting-period, or final-test outcomes.

The 12 ordered inputs are amount, two circular time-of-day values, six customer-history values, and three terminal-history values. Definitions and time boundaries are in [history results](history-results.md). Customer/terminal IDs identify history; they are not numeric predictors. Labels, label-availability timestamps, and simulator scenarios are not prediction inputs.

## Selection and policy

Six fixed candidates were compared with five supervised fits per run; a duplicate run checked reproducibility. Selection prioritized validation recall at a 1% false-positive limit, then fewer false positives. A shallow tree offered an alternative with fewer false alarms and faster prediction; the selected model does not dominate every business preference.

Policy v1 sends scores at least `0.8649648578340251` to review. Scores are uncalibrated classifier outputs, not reliable fraud probabilities. There is no assumed monetary loss/review-cost model.

Policy, parameters, feature order, versions, and fingerprints are in `configs/policy_v1.json`. The original artifact is `models/policy_v1/model.joblib`, kept outside Git. Exact restoration requires its verified artifact bundle or original matching bytes; retraining does not automatically recreate the historically assessed artifact.

## Evaluation evidence

| Measurement | Validation | Final period |
| --- | ---: | ---: |
| Fraud caught / cases | 436 / 710 | 268 / 375 |
| Genuine payments flagged / cases | 276 / 27,678 | 174 / 14,744 |
| Recall | 61.41% | 71.47% |
| Precision | 61.24% | 60.63% |
| False-positive rate | 0.9972% | **1.1801%** |
| Average precision | 0.612316 | 0.701560 |

The final false-positive rate exceeded the validation target. The threshold and model were not adjusted afterward. Final predictions cover February 22 through March 1, 2026, with delayed outcomes assessed retrospectively as of March 9. See [final assessment](final-assessment.md) for counts, descriptive intervals, and provenance.

Measured model-only single-row prediction p95 was approximately 0.63 ms in one local benchmark. Full local scoring requests including history and durable writes measured 109-115 ms p95 across two demo runs. These are different scopes, with hardware and methods documented in [model comparison](model-comparison.md) and [service guide](scoring-api.md).

## Limitations and failure behavior

- All data are synthetic. Amount-defined and compromise scenarios simplify fraud; transfer to real payment behavior is unestablished.
- Label arrival is assumed complete and exactly seven days later. Early/late/corrected outcome events are rejected by this service version.
- One final eight-day period cannot establish stable generalization. Shared histories and threshold selection limit simple binomial uncertainty intervals.
- Cold/sparse history defaults are explicit, but small cold-history group counts do not support reliable group-performance conclusions.
- Current and simultaneous transactions are excluded from prior history; callers must submit complete timestamp groups and ordered events.
- No demographic fairness assessment is supported: the simulator has no relevant real demographic data.
- No calibrated probability, actual money saved, production readiness, throughput guarantee, or payment-network operation is claimed.

The original final period is consumed evidence. Further model changes require a new honest evaluation protocol. Serving maintenance should preserve the frozen policy's semantics, rather than tune to the observed test.
