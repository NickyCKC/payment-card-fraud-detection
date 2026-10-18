# RBF kernel landmark comparison

Status: six fits, frozen validation decisions, later evaluation, and independent reconciliation complete. See [Decision 025](decisions/025-test-training-only-kernel-landmark-coverage.md) and the [reviewed aggregate results](kernel-classifiers-results.json).

Both models use training-only log-amount scaling and an approximate RBF similarity representation. Only landmark selection differs: standard random training rows, or a fixed cap of 256 examples per class. The downstream class-balanced logistic classifier and kernel width are identical. The three disjoint later periods contain 251 frauds and 170,635 genuine payments, with zero simulated label delay.

| Recipe | Fraud caught | Missed fraud | False alarms | Actual pooled FPR | Recall | Precision | F1 | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Preserved leaf-5 forest reference | 207 | 44 | 94 | 0.05509% | 82.47% | 68.77% | 0.7500 | 0 |
| Random landmarks | 61 | 190 | 64 | 0.03751% | 24.30% | 48.80% | 0.3245 | 1 |
| Class-balanced landmarks | 100 | 151 | 186 | 0.10900% | 39.84% | 34.97% | 0.3724 | 2 |

Neither kernel recipe is eligible: random selection breaches 0.1% in Period 1; balanced selection breaches in Periods 1 and 3. The random model's low pooled FPR hides its breach and its zero alerts in the next two periods. The user's best observed eligible recipe remains the [daily-relative-phase forest](forest-time-views.md): **208/251 frauds caught, 43 misses, and 101/170,635 false alarms (0.05919% FPR)** with no period breach. The chart's reused forest comparator is the older elapsed-time leaf-5 reference, not that daily-phase model.

| Period (frauds / genuine) | Random: caught / false alarms (FPR) | Balanced: caught / false alarms (FPR) |
| --- | ---: | ---: |
| 1 (119 / 56,842) | 61 / 64 (0.11259%) | 36 / 105 (0.18472%) |
| 2 (57 / 56,906) | 0 / 0 (0%) | 19 / 24 (0.04217%) |
| 3 (75 / 56,887) | 0 / 0 (0%) | 45 / 57 (0.10020%) |

## Coverage and training checks

| Period | Random genuine / fraud landmarks | Balanced genuine / fraud landmarks | Logistic iterations, random / balanced |
| --- | ---: | ---: | ---: |
| 1 | 512 / 0 | 256 / 204 | 33 / 22 |
| 2 | 512 / 0 | 256 / 256 | 36 / 25 |
| 3 | 509 / 3 | 256 / 256 | 40 / 35 |

Ordinary sampling omitted fraud landmarks entirely in the first two fits. Training-only class-aware coverage increases pooled capture, but worsens Period 1 and does not make the recipe useful at the required budget. Because the first balanced basis contains 460 rather than 512 rows, this is not a perfectly matched basis-size intervention in every period. No fit reached the 1,000-iteration cap and no training warnings were recorded. Measured fit times were 1.29–4.27 seconds on this machine with four numerical threads; these exclude validation scoring, serialization, input auditing, and full-request latency. No inference or service latency claim follows from them.

Validation-100%-recall thresholds catch 250/251 later frauds for both kernel rules, but flag 72.86% and 66.85% of genuine payments, respectively. These policies are unsuitable. Hindsight full-recall thresholds still require 30.43–75.05% FPR across the new models/windows, and use evaluation labels solely as diagnostics.

![Chronological kernel results and full-recall costs](kernel-classifiers.png)

## Decision and limitations

Reject both fixed kernel recipes. This tests one width, approximation budget, classifier regularization, seed, and input geometry; it does not reject every kernel or exact SVC. The basis and scaler use only training data, while model and threshold choices use validation. The later data has been repeatedly explored, so these results remain development evidence rather than an independent final assessment.

Next return to a targeted intervention in the stronger forest: vary how many input features each split can consider, keeping its daily-phase view, leaf size, class weights, trees, and chronological protocol fixed. The hypothesis is that a larger feature candidate set can expose discriminative inputs more reliably, at the cost of greater tree correlation and training work. Predeclare the variants before fitting; no feature-coverage experiment is implemented here.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_kernel_classifiers fit
.\.venv\Scripts\python.exe -m scripts.run_kernel_classifiers evaluate
.\.venv\Scripts\python.exe -m scripts.run_kernel_classifiers report
```

Fit used training-only scaling and landmarks, then froze all six models and validation thresholds before later predictions. Verified checkpoints can resume interrupted fitting; the completed freeze prevents another fit. Evaluation is guarded against repetition. The report reconciled 12 new and six preserved score vectors and independently checked 153 operating points. All 150 local tests pass, including five new checks for training landmark identity, exact standard-library random behavior, later-transform immutability, serialization/scaler correctness, and invalid protocols. Models and row-level scores remain ignored under `reports/kernel-classifiers/`. No result is promoted to the frozen service.
