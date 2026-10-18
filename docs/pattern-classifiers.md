# Scaled linear and neural payment-pattern classifiers

Status: settings fixed and implementation prepared; fitting and evaluation pending. The new pipelines drop absolute elapsed `Time`, log-transform `Amount`, and normalize from training only, then fit balanced logistic or neural classifiers. Both compare with the saved leaf-5 forest under the same windows, zero delay, and 0.1% false-positive budget. See [Decision 020](decisions/020-scaled-linear-and-neural-patterns.md).

From the repository root with the existing experiment dependencies:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_pattern_classifiers fit
.\.venv\Scripts\python.exe -m scripts.run_pattern_classifiers evaluate
.\.venv\Scripts\python.exe -m scripts.run_pattern_classifiers report
```

Completed checkpoints can resume interrupted fitting. All six new models and validation thresholds freeze before later predictions. Training warnings are retained; a fixed neural epoch budget is not a convergence claim. Runtime reports, models, and scores remain ignored under `reports/pattern-classifiers/`. No prior model or service policy is replaced automatically.
