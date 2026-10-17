# Original Kaggle notebook: execution and matched comparison

**Completed all 63 original code cells from version 70**, including exploratory plots, outlier filtering, learning curves, grid/random searches, NearMiss/SMOTE experiments, and both 20-epoch neural networks. Then fitted three gradient-boosting controls on the author's supplied training matrices. No simulated label delay or synthetic transaction dataset was used. The original project policy remains unchanged.

Source: Janio Martinez Bachmann's [Credit Fraud || Dealing with Imbalanced Datasets](https://www.kaggle.com/code/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets/notebook). Original dataset: [Worldline/ULB credit-card fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), downloaded from the CSV mirror used by the [official TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). Source and dataset SHA-256 values are pinned in the runner and [provenance record](../third_party/kaggle_credit_fraud/provenance.json).

## What was reproduced

Used the original 284,807 transactions, including 492 frauds. Preserved full-data RobustScaler fitting; the original last-fold StratifiedKFold split; unseeded shuffling; the 492-fraud/492-genuine subset; sequential IQR filtering of V14/V12/V10; the original classifier grids; 100-split learning curves; NearMiss label-array choices; nested SMOTE/search placement; last-fold estimator selection; shared estimator-reference effects; and the author's classification/ROC/precision-recall/accuracy evaluations. These choices were requested explicitly and were not corrected.

The code required API compatibility edits: local CSV path, `fit_sample` → `fit_resample`, SMOTE `ratio` → `sampling_strategy`, the removed Dense import path, Adam `lr` → `learning_rate`, and neural `predict_classes` → argmax of the same predictions. Each edited cell is recorded in [the result ledger](notebook-reproduction-results.json). No global seed, new hyperparameter tuning objective, label delay, or alternative split was inserted.

This is execution of the original workflow with documented compatibility adaptations, not an assertion of byte-identical historical execution. Python 3.11.4, NumPy 1.26.4, pandas 1.5.3, scikit-learn 1.3.2, imbalanced-learn 0.11.0, TensorFlow/Keras 2.15.0 and the remaining pinned dependencies ran in a separate environment. The source contains unseeded operations and does not lock its historical environment, so matching published numbers bit-for-bit is not claimed. One full notebook execution completed; no runs were selected for favorable metrics.

## Author's original evaluations

The author's original test population has **56,961 transactions: 98 frauds and 56,863 genuine payments**. The original training split has 227,846 rows. All rows below use this same test population and default class predictions; no threshold optimization was added.

| Original notebook evaluation | Fraud caught | Genuine flagged | Accuracy | Precision | Recall | Fraud F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NearMiss logistic, last fold | 86 | 5,183 | 90.8797% | 1.63% | 87.76% | 0.0320 | 0.0494 |
| SMOTE logistic, last CV fold | 84 | 779 | 98.6078% | 9.73% | 85.71% | 0.1748 | 0.6993 |
| Undersampled neural network | 91 | 1,971 | 96.5274% | 4.41% | 92.86% | 0.0843 | 0.7494 |
| SMOTE neural network | 71 | 21 | 99.9157% | 77.17% | 72.45% | 0.7474 | 0.6896 |

The notebook's SMOTE logistic AP is about **0.70** in this run. Its high recall at the default class boundary comes with hundreds of false alarms. The SMOTE neural network makes far fewer false alarms and has much higher precision/F1 at its default boundary, despite lower overall average precision. A ranking metric and a single decision threshold answer different questions.

The filtered small test population contains **190 rows: 93 frauds and 97 genuine payments**. These metrics are kept separate from the naturally imbalanced test above:

| Author's small-test evaluation | Fraud caught | Genuine flagged | Accuracy | Precision | Recall | Fraud F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic after full SMOTE refit | 87 | 1 | 96.3158% | 98.86% | 93.55% | 0.9613 |
| K-nearest neighbors | 83 | 3 | 93.1579% | 96.51% | 89.25% | 0.9274 |
| Support vector classifier | 83 | 2 | 93.6842% | 97.65% | 89.25% | 0.9326 |
| Decision tree | 82 | 4 | 92.1053% | 95.35% | 88.17% | 0.9162 |

The source's final accuracy-only table prints **96.3158%** for its row labeled Random UnderSampling and **98.6078%** for Oversampling (SMOTE). These values are preserved exactly as produced. The first uses the small test and a shared logistic estimator already refitted on full SMOTE data; the second uses the original test and the last search-fold estimator. They are the author's outputs, not a newly matched comparison.

The original NearMiss cross-validation section produced accuracy 0.7928, precision 0.0018, recall 0.2056, and F1 0.0036. Its SMOTE cross-validation section produced accuracy 0.9697, precision 0.0626, recall 0.9112, and F1 0.1161. Training cross-validation ROC-AUC values were logistic 0.9754, KNN 0.9277, SVC 0.9790, and tree 0.9207. Exact values, classification reports, continuous-score ROC-AUC, and hard-prediction ROC-AUC are in the JSON record; no averaging across these populations is performed.

## Matched comparison with our model configuration

Our frozen model expects 12 customer/terminal features; this dataset supplies 30 PCA/amount/time features and no customer/terminal identifiers. We therefore **retrained the same histogram gradient-boosting family and fixed settings** on the author's feature matrices. This compares classifiers, not the complete history/API system or the original fitted model binary. All controls use 100 boosting iterations, 15 maximum leaf nodes, minimum leaf size 30, learning rate 0.1, L2 1, balanced weights, no early stopping, and seed 42. No control uses delayed labels.

For the most direct pair, the notebook's full-refit logistic model and our boosting model both fit the **identical full SMOTE matrix**, then score the identical original test. The logistic evaluation here is supplemental to the notebook's printed last-fold result, so the distinction is explicit:

| Same original test population | Fraud caught | Genuine flagged | Precision | Recall | Fraud F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Notebook logistic, full SMOTE refit (supplemental matched evaluation) | 85 | 651 | 11.55% | 86.73% | 0.2038 | 0.7696 |
| Our boosting configuration, identical full SMOTE training matrix | 75 | 14 | 84.27% | 76.53% | 0.8021 | 0.8120 |
| Our boosting configuration, original natural training matrix | 74 | 15 | 83.15% | 75.51% | 0.7914 | 0.8127 |

At default decision boundaries, matched SMOTE boosting catches **10 fewer frauds but produces 637 fewer false alarms** than the full-refit logistic model. It has higher F1 and average precision. This is the measured trade-off; it does not establish superiority at every threshold. No threshold adjustment was made to make our model catch the same number of frauds.

The notebook's SMOTE neural network catches 71 frauds with 21 false alarms; SMOTE boosting catches 75 with 14. Both use the same source SMOTE matrix, but the neural network withholds its last 20% for validation during fitting, as the source specifies. They therefore do not fit identical effective row sets. Natural-data boosting has almost the same AP as SMOTE boosting, so this run does not establish that SMOTE is necessary for this configuration.

![Precision-recall comparison on the shared original test population](notebook-matched-precision-recall.png)

On the exact small training/test matrices, boosting catches 87 frauds with one false alarm, matching the notebook's small-test logistic precision, recall, and F1. On the original test, boosting trained on the small subset catches 95 frauds with 1,543 false alarms. The experiment records that the small training subset overlaps 164 original-test rows; this was preserved rather than repaired. These supplemental results illustrate why the small and original test populations must remain identified.

## Relationship to the existing system

The existing policy remains a separate experiment: synthetic payments, 12 behavioral features, seven-day label availability, chronological evaluation, a validation-selected threshold, and a single frozen final assessment. This reproduction instead uses real anonymized source records, 30 static features, immediate label availability for training/evaluation, and the author's splitting/evaluation choices. Differences between those datasets' headline metrics cannot be attributed to an improvement in the existing system. The API continues serving the unchanged v1 artifact.

## Run and inspect

From the repository root in Windows PowerShell, create the separate environment; do not install this lock into the original `.venv`:

```powershell
py -3.11 -m venv reports/notebook-runtime/.venv
reports/notebook-runtime/.venv/Scripts/python.exe -m pip install -r requirements-notebook.txt
reports/notebook-runtime/.venv/Scripts/python.exe -m pip check
reports/notebook-runtime/.venv/Scripts/python.exe -u -m scripts.reproduce_kaggle_notebook --output reports/notebook-reproduction/another-run
.\.venv\Scripts\python.exe -m scripts.report_notebook_reproduction --run reports/notebook-reproduction/another-run
.\.venv\Scripts\python.exe -m scripts.check_project
```

The original completed run is under `reports/notebook-reproduction/run/`: `executed.ipynb`, 63-cell progress/result ledgers, all generated figures, split IDs, initial NumPy state, and matched row-level scores. The original source/API response and combined execution log are in its parent directory. Output directories must be new, preventing accidental overwrite. Full runtime/source/data/row artifacts remain ignored; tracked aggregate evidence is [notebook-reproduction-results.json](notebook-reproduction-results.json). Source licensing is preserved in [third-party notices](../THIRD_PARTY_NOTICES.md).

All 80 local tests passed, including three new checks for compatibility changes preserving original evaluation statements, metric reconciliation, and controls using exactly the supplied training matrices. Saved score vectors reproduce the reported comparison AP. Frozen policy verification passed before and after. The original final evaluator was not invoked. The separate dependency environment passed `pip check`; hosted CI and bit-for-bit repeatability of unseeded notebook results are not claimed.
