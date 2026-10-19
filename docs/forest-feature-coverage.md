# Daily-phase forest split feature coverage

Status: six fits, frozen-threshold later evaluation, and independent reconciliation complete. See [Decision 026](decisions/026-isolate-forest-split-feature-coverage.md) and the [reviewed aggregate results](forest-feature-coverage-results.json).

All recipes use the same 31-input daily-relative-phase view, 300 trees, leaf size 5, balanced class weights, seed 42, three chronological windows, and zero simulated delay. Only max_features changes. Later periods contain 251 frauds and 170,635 genuine payments in total.

| Split feature budget | Fraud caught | Missed fraud | False alarms | Pooled FPR | Recall | Precision | F1 | Period breaches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Square root (reference) | 208 | 43 | 101 | 0.05919% | 82.87% | 67.31% | 0.7429 | 0 |
| Half of inputs | 201 | 50 | 134 | 0.07853% | 80.08% | 60.00% | 0.6860 | 1 |
| All inputs | 179 | 72 | 117 | 0.06857% | 71.31% | 60.47% | 0.6545 | 0 |

The half-feature version breaches the user's ceiling in Period 1 despite its lower pooled FPR. The all-feature version stays within the ceiling in every period but catches 29 fewer frauds than the reference and produces 16 more false alarms. Neither replaces the reference. The result supports retaining split-level feature randomness for this recipe; it does not establish a causal explanation for all forests or an optimal fraction globally.

| Period (frauds / genuine) | Reference: caught / false alarms | Half | All |
| --- | ---: | ---: | ---: |
| 1 (119 / 56,842) | 103 / 48 | 100 / 95 | 82 / 23 |
| 2 (57 / 56,906) | 44 / 20 | 43 / 7 | 42 / 42 |
| 3 (75 / 56,887) | 61 / 33 | 58 / 32 | 55 / 52 |

Half-feature Period 1 FPR is 0.16713%, above 0.1%. Validation selected the half-feature candidate over the all-feature candidate in each period; this does not rescue its later breach. Validation-100%-recall thresholds flag every later genuine payment for both candidates, so they are unsuitable. Even hindsight full-recall thresholds require 100% FPR except for half-feature Period 2 (30.76%); these are diagnostics that use later labels, not eligible policies.

Measured fitting took 19.47, 50.66, and 87.44 seconds for the half-feature versions; 36.21, 90.75, and 150.77 seconds for all-feature versions. These timings use the recorded four-job forest configuration on this machine and exclude validation scoring, serialization, input auditing, and full-request latency. No inference-speed conclusion is drawn from fit time.

![Later-period forest feature-coverage comparison](forest-feature-coverage.png)

All 12 new and six preserved score vectors reconcile, with 153 operating points independently checked. All 152 local tests pass. Two new checks confirm that copied reference parameters are preserved and actual fitted trees receive the intended feature counts; invalid reference views are rejected. The chart was visually inspected. No original-final evaluation or service promotion was performed.

## Decision and remaining uncertainty

Retain the square-root daily-phase forest as the highest-capture eligible observed recipe. The data spans only two days and has been repeatedly explored; the comparison is development evidence rather than an independent final assessment. A single seed and a one-fraud improvement over the older leaf-5 reference do not establish a reliable gain.

Next check the leading recipe's sensitivity to training randomness, rather than searching another unrelated model family. Predeclare additional seeds and any equal-weight seed average, freeze their validation thresholds before later predictions, and report individual and averaged policies. Do not select a lucky seed after viewing later outcomes. This stability experiment is planned, not implemented here.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_feature_coverage fit
.\.venv\Scripts\python.exe -m scripts.run_forest_feature_coverage evaluate
.\.venv\Scripts\python.exe -m scripts.run_forest_feature_coverage report
```

The six new fits use the original card data, zero simulated label delay, identical chronological windows, and the preserved daily-phase forest parameters with only max_features changed. All model/validation choices freeze before later predictions. Verified checkpoints can resume interrupted fitting. Do not repeat evaluation after its start marker. Models and row-level scores remain ignored under `reports/forest-feature-coverage/`.
