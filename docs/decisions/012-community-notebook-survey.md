# Decision 012: Replicate several community fraud implementations

## Objective and selection

The user requested more implementations from the Code section of the original Kaggle dataset. Inspect that page and fetch the notebook source through the public Kaggle kernel API. Verify each selected notebook's metadata lists `mlg-ulb/creditcardfraud`, then pin its version and UTF-8 source SHA-256 before valid execution. Choose method diversity rather than reported accuracy or favorable replication outcomes.

Selected notebooks:

- [Gabriel Preda, Predictive Models](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models), version 34: reproduce RF, AdaBoost and XGBoost modeling/evaluation sections. Extract the original literal constants from its import cell; omit EDA and unselected CatBoost/LightGBM branches. This is a selected-section reproduction, not execution of every model in that notebook.
- [Tushar Dobal, Isolation Forest](https://www.kaggle.com/code/tushardobal/credit-card-fraud-detection-using-isolation-forest), version 2: execute all code cells, including Isolation Forest, balanced RF, and RF after SMOTE. Preinstall the pinned dependency instead of running the notebook's shell install; cap RF jobs at four.
- [Shivam Bansal, Semi Supervised Classification using AutoEncoders](https://www.kaggle.com/code/shivamb/semi-supervised-classification-using-autoencoders), version 4: execute the complete credit-card model flow through its final classification, including both visualizations. Omit the HTML-only display cell and unrelated later Titanic example. The method trains an autoencoder on normal records and fits logistic regression on its latent features; it does not classify by a reconstruction-error threshold.

## Evaluation

Use the same byte-verified original 284,807-row dataset as the previous reproduction. Do not simulate label delay. Preserve each source's own preprocessing, sample selection, split, hyperparameters, native metrics and decision boundaries. Execute original source cells rather than loosely reimplementing their algorithms. Log adaptations, outputs and completion. A numeric line-width compatibility substitution permits the autoencoder's older Matplotlib scatter call; it does not change modeling data or choices.

Add fraud-class precision, recall, F1, counts, average precision and continuous-score ROC-AUC consistently. Keep the source's accuracy and any hard-prediction ROC-AUC visible. For anomaly scores, reverse the Isolation Forest score direction so larger scores mean more suspicious. Supplemental metrics do not replace the author's outputs.

Fit our fixed gradient-boosting configuration on corresponding training matrices and evaluate the same rows. For the autoencoder, also fit logistic regression directly on the scaled raw representation pool; compare the same train/validation row indices to test whether compression adds value. Instrument a single original train/test split by passing an additional index vector to the same split operation, retaining the exact arrays and random-state progression. Do not resplit to favor a control.

## Scope and limits

These are separate native evaluations, not one common benchmark. Preda's native RF/AdaBoost use a validation subset, while XGBoost uses its separate test subset. Dobal uses another random split. Bansal's classifier uses a deliberately enriched subset containing 3,000 normal records and all 492 frauds, rather than natural prevalence. Keep all denominators and populations explicit; do not rank authors by raw F1 across these setups. Add RF/AdaBoost test metrics on Preda's existing test population as supplemental comparisons.

The selected source choices are preserved even where they involve full-data preprocessing or evaluation-dependent sample selection. Library defaults can differ from historical environments. Autoencoder initial weights remain unseeded as in the source; no bit-identical published neural result is claimed. No policy or feature changes follow from this survey. The existing synthetic final assessment remains consumed and unchanged.

## Provenance and checks

Use the isolated Python 3.11 environment with the existing notebook lock plus XGBoost 1.7.6. Keep downloaded sources, complete/adapted execution notebooks, row-level scores, figures and runtime under ignored paths. Track only the runner, locked requirements, selected-source configuration, attribution, aggregate evidence and reviewed charts. Original source is not redistributed. RF/XGBoost execution resource caps are disclosed and are not treated as speed benchmarks.

The source guard rejected two preliminary fingerprints computed using Windows default text decoding; correct them using explicit UTF-8 before those notebooks execute models. One autoencoder attempt stopped at its first plot, before any model fit; retain that failed artifact and use the first completed compatibility-corrected run. Neither correction selected results based on model performance.

## Outcome

All selected sections completed: 72 original code cells across three authors. Recount all 16 saved evaluation vectors independently, using zero for raw decision functions and 0.5 for probability outputs; preserve native model class decisions. Six new tests pass with the existing 80 tests. See [the reviewed survey](../kaggle-community-survey.md) and [aggregate evidence](../kaggle-survey-results.json).

RF and RF+SMOTE are credible further candidates on these static features. Isolation Forest underperforms the supervised alternatives in its source split. The autoencoder adds no measured benefit over raw logistic in its enriched subset. Keep the existing policy unchanged and investigate random forests under a common operating objective before any future model decision.
