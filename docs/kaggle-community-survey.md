# Community implementation survey on the original credit-card dataset

Three additional Kaggle notebooks were selected for distinct approaches: supervised tree ensembles, anomaly detection, and an autoencoder representation. Each source's metadata lists `mlg-ulb/creditcardfraud`, matching the original Worldline/ULB dataset. The dataset Code page is [here](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/code).

The experiments use the same verified 284,807-row original CSV as the previous reproduction. No simulated label delay, synthetic payment CSV, or changes to frozen policy v1 are involved. The comparisons below preserve the authors' native populations and model choices; matched controls use identical training/evaluation matrices. They are not one common benchmark across authors.

## Sources and reproduced scope

| Author and source | Version | Reproduced implementation | Scope |
| --- | ---: | --- | --- |
| [Gabriel Preda: Predictive Models](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models) | 34 | Random forest, AdaBoost, XGBoost | 15 selected source cells; original constants extracted from cell 3. EDA, CatBoost and LightGBM sections were not selected. |
| [Tushar Dobal: Isolation Forest](https://www.kaggle.com/code/tushardobal/credit-card-fraud-detection-using-isolation-forest) | 2 | Isolation Forest, balanced random forest, RF after SMOTE | All code cells; dependency install replaced with a preinstalled-lock note. RF jobs capped at four. |
| [Shivam Bansal: Semi Supervised Classification using AutoEncoders](https://www.kaggle.com/code/shivamb/semi-supervised-classification-using-autoencoders) | 4 | Autoencoder trained on normal records, then logistic regression on latent features | All 12 credit-card modeling/plotting cells through classification. HTML-only display and the later unrelated Titanic example excluded. |

Original source cells are executed, not approximated with a new algorithm implementation. Versions, UTF-8 source hashes, selected cells, adaptations and outputs are recorded in [the aggregate evidence](kaggle-survey-results.json) and `configs/kaggle_survey.json`. The separate Python 3.11 environment retains the prior notebook dependency lock and adds XGBoost 1.7.6. Resource limits and one numeric Matplotlib line-width compatibility change are recorded; preprocessing, sampling, split choices and model hyperparameters are preserved.

## 1. Preda: supervised ensembles

The source uses a random 64%/16%/20% training/validation/test allocation with seed 2018. Training contains 182,276 payments and 290 frauds; validation contains 45,569 payments and 102 frauds; test contains 56,962 payments and 100 frauds. Inputs are Time, Amount and V1–V28. Models are RF with 100 trees, AdaBoost with 100 stumps and learning rate 0.8, and XGBoost with depth two, learning rate 0.039, and validation-AUC early stopping.

RF averages predictions from many trees. AdaBoost successively emphasizes difficult labeled examples. XGBoost adds trees to improve the model's loss. These all learn from fraud labels, unlike Isolation Forest's anomaly approach.

Native RF/AdaBoost evaluations use validation, while native XGBoost uses test. RF/AdaBoost test scores below are explicitly supplemental; their fitting data remains unchanged. Our fixed histogram gradient-boosting configuration trains once on the same training records and is evaluated on both populations without threshold tuning.

| Validation: 102 frauds / 45,569 payments | Caught | False alarms | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source RF | 72 | 7 | 91.14% | 70.59% | 0.7956 | 0.7533 |
| Source AdaBoost | 68 | 9 | 88.31% | 66.67% | 0.7598 | 0.7611 |
| Our boosting configuration | 80 | 33 | 70.80% | 78.43% | 0.7442 | 0.7823 |

| Test: 100 frauds / 56,962 payments | Caught | False alarms | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source RF, supplemental test evaluation | 78 | 6 | 92.86% | 78.00% | 0.8478 | 0.8413 |
| Source AdaBoost, supplemental test evaluation | 70 | 12 | 85.37% | 70.00% | 0.7692 | 0.8175 |
| Source XGBoost | 78 | 7 | 91.76% | 78.00% | 0.8432 | 0.8303 |
| Our boosting configuration | 83 | 34 | 70.94% | 83.00% | 0.7650 | 0.8270 |

**Random forest is a credible candidate for further investigation.** On this test split it has higher F1 and AP than our boosting configuration. Boosting catches five additional frauds while creating 28 additional false alarms. Neither outcome establishes dominance at every threshold. The source's original RF/AdaBoost ROC-AUC uses hard predictions; continuous-score ROC-AUC and all accuracy/classification reports are additionally recorded without replacing those native metrics. XGBoost's native headline metric is continuous-score ROC-AUC; its threshold-0.5 class metrics above are supplemental.

## 2. Dobal: anomalies versus supervised fraud detection

The source uses an 80%/20% random split with seed 42 and no stratification. Its test contains 56,962 payments and 98 frauds. Isolation Forest has 200 trees and contamination 0.0017. The supervised comparisons are a 300-tree balanced RF and an unweighted 300-tree RF after training-only SMOTE. Original Time/Amount/V1–V28 inputs are retained without adding scaling.

Isolation Forest looks for unusual records. An unusual payment is not necessarily fraudulent; its effectiveness must be measured against labels. Its original 99.7577% accuracy accompanies only 28 of 98 frauds caught, with 68 false alarms.

| Same test: 98 frauds / 56,962 payments | Caught | False alarms | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source Isolation Forest | 28 | 68 | 29.17% | 28.57% | 0.2887 | 0.1913 |
| Source balanced RF | 74 | 1 | 98.67% | 75.51% | 0.8555 | 0.8811 |
| Source RF + SMOTE | 83 | 11 | 88.30% | 84.69% | 0.8646 | 0.8832 |
| Our boosting, original training matrix | 88 | 61 | 59.06% | 89.80% | 0.7126 | 0.8474 |
| Our boosting, same SMOTE matrix | 89 | 118 | 43.00% | 90.82% | 0.5836 | 0.8784 |

SMOTE expands the training set from 227,845 to 454,902 records. Its RF catches nine additional frauds versus balanced RF, with ten additional false alarms. It has slightly higher F1/AP, while balanced RF has much higher precision. These measured trade-offs do not establish a statistically reliable or universally preferable winner.

Both RF variants have higher F1 than our boosting controls at their default decisions. Our boosting catches more fraud but creates more false alarms. Within boosting, SMOTE raises AP while lowering default-threshold F1: score ranking and the chosen class boundary can move in different directions. No evaluation-set threshold tuning was added to favor either method. The original 300-tree RF+SMOTE fit completed at full size; its long runtime was retained rather than reducing the source configuration.

## 3. Bansal: autoencoder features

The source converts Time to hour-of-day, fits a full-data MinMaxScaler, trains an autoencoder on 2,000 normal records with 20% held for validation, and extracts 50-dimensional features. Logistic regression is then trained/evaluated on representations of 3,000 normal payments and all 492 frauds. The actual classification validation sample contains **873 records, including 131 frauds (15.01%)**. That is a deliberately enriched population, not the original 0.17% fraud frequency.

The autoencoder learns to compress and reconstruct inputs; here logistic regression makes the final fraud decision from compressed features. The source does not use reconstruction error as its fraud threshold. To assess the value of compression, the controls use the same classifier train/validation row indices with either latent features or the corresponding scaled raw inputs. Split instrumentation is tested to preserve arrays and random-state progression exactly.

| Same enriched validation rows | Caught / 131 | False alarms | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Source autoencoder + logistic | 122 | 0 | 100.00% | 93.13% | 0.9644 | 0.9998 |
| Plain logistic on raw inputs, control | 125 | 0 | 100.00% | 95.42% | 0.9766 | 0.9999 |
| Our boosting on latent features | 130 | 1 | 99.24% | 99.24% | 0.9924 | 0.9997 |
| Our boosting on raw inputs | 131 | 2 | 98.50% | 100.00% | 0.9924 | 1.0000 |

**This run does not demonstrate a benefit from the autoencoder.** Plain logistic regression catches three additional frauds with the same zero false alarms. The raw boosting control has the same F1 as latent boosting, with a different recall/false-alarm trade-off. These observations concern this enriched source evaluation and one unseeded neural fit. They do not establish real-transaction precision or prove autoencoders are universally inferior. Autoencoder pretraining and full-data scaling remain as in the source; library defaults can also differ from the historical environment.

## Reading the results

![Fraud F1 compared within each original validation/test population](kaggle-survey-f1.png)

Each panel is a separate evaluation population. A 0.99 F1 on the enriched autoencoder subset cannot be ranked directly against 0.85 F1 on a naturally imbalanced test. The fixed boosting configuration also uses 30 raw or 50 latent source features rather than the existing system's 12 behavioral features, so these experiments compare classifier configurations, not the full API/history system.

The random-forest results justify a future controlled comparison under a common review/false-positive budget. They do not justify replacing the frozen system immediately. SMOTE results on static PCA features also do not remove the invalid count/flag/ratio combinations measured earlier when applying ordinary SMOTE to the project's historical features.

Accuracy, classification reports, hard/continuous-score ROC-AUC, AP, confusion counts and runtime records are preserved in the JSON evidence. Default/native class decisions are retained; no threshold search was performed to improve these results. These data and evaluation periods are now explored and cannot become untouched future test evidence. No model is promoted to the service.

## Reproduce and inspect

Use the separate notebook environment, the original CSV already downloaded by the previous reproduction, and a new output directory for each run. From the repository root in Windows PowerShell:

```powershell
reports/notebook-runtime/.venv/Scripts/python.exe -m pip install -r requirements-survey.txt
reports/notebook-runtime/.venv/Scripts/python.exe -m pip check
reports/notebook-runtime/.venv/Scripts/python.exe -u -m scripts.replicate_kaggle_survey preda --output reports/kaggle-survey/new/preda
reports/notebook-runtime/.venv/Scripts/python.exe -u -m scripts.replicate_kaggle_survey dobal --output reports/kaggle-survey/new/dobal
reports/notebook-runtime/.venv/Scripts/python.exe -u -m scripts.replicate_kaggle_survey bansal --output reports/kaggle-survey/new/bansal-compatible
.\.venv\Scripts\python.exe -m scripts.report_kaggle_survey --runs reports/kaggle-survey/new
.\.venv\Scripts\python.exe -m scripts.check_project
```

Use the [previous reproduction setup](notebook-reproduction.md) to create the Python 3.11 environment first if needed. Original source downloads remain in `reports/kaggle-survey/sources/`; completed executed sections, figures and saved scores are under `reports/kaggle-survey/runs/`. The first Bansal attempt stopped at a plotting incompatibility before any model fit; the completed run is `bansal-compatible`. Earlier rejected decoding fingerprints and that failed attempt did not produce model results used for selection. See [decision 012](decisions/012-community-notebook-survey.md).

All three selected executions completed: **72 original code cells** in total (15 Preda, 45 Dobal, 12 Bansal), seven source model pipelines and six supplemental control fits. All 16 saved evaluation vectors were independently reconciled against their reported confusion counts, precision, recall, F1, AP and ROC-AUC. The helper distinguishes raw decision-function scores from probability scores and retains the anomaly-score direction.

All **86 local tests passed**, including six new checks for source integrity, scope, compatibility/resource-only adaptations, unchanged split arrays/RNG, literal-only constant extraction, and saved-score reconciliation. The isolated dependency environment passed `pip check`. Frozen-policy verification passed before and after; the original final evaluator was not invoked. Hosted CI and repeatability of unseeded neural weights were not tested. One initial runner snapshot remains under ignored reports to account for the later graphics-only compatibility edit; model choices are unchanged across that edit.
