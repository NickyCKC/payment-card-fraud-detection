# Weighted forest leaf-size experiment

Status: fixed protocol and implementation prepared; real-data fitting and evaluation pending. Compare new leaf sizes 5 and 20 against the verified saved leaf-size-1 forest across the same three chronological windows, with no label delay. See [Decision 016](decisions/016-forest-leaf-size-and-recall-targets.md).

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_forest_leaf_experiment fit
.\.venv\Scripts\python.exe -m scripts.run_forest_leaf_experiment evaluate
```

Repeat `fit` after an interruption to verify and skip completed checkpoints. Once all six fits are frozen, proceed to `evaluate`. Evaluation is guarded against repeating. Runtime artifacts remain ignored in `reports/forest-leaf-experiment/`. The baseline and original policy are preserved.
