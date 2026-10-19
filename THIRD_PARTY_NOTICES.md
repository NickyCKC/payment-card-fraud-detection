# Third-party notices

The simulator in `third_party/handbook/simulator.py` is derived from the code in the Fraud Detection Handbook's `Chapter_3_GettingStarted/SimulatedDataset.ipynb` at commit `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`.

- Source: https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook
- Code license: GNU General Public License, version 3. The full upstream notice and license are preserved in `third_party/handbook/LICENSE` and the project `LICENSE`.
- Adaptations: extract the six simulator functions, replace the dataset's group application with per-customer concatenation for pandas 3 compatibility, and pass the requested start date to transaction generation.
- Provenance and file hashes: `third_party/handbook/provenance.json`.
- Refresh command: `python scripts/vendor_simulator.py`. This downloads the pinned source and license, extracts functions without executing notebook cells, and regenerates provenance.

Project documentation is newly written. The handbook's prose is not copied into this repository.

## Kaggle notebook reproduction

The separately requested reproduction executes version 70 of Janio Martinez Bachmann's [Credit Fraud || Dealing with Imbalanced Datasets](https://www.kaggle.com/code/janiobachmann/credit-fraud-dealing-with-imbalanced-datasets). Kaggle identifies the notebook license as Apache 2.0; the license is preserved in `third_party/kaggle_credit_fraud/LICENSE`, with source/data provenance in `third_party/kaggle_credit_fraud/provenance.json`. The original downloaded source and adapted executed notebook stay in ignored local reports. Compatibility substitutions are recorded per cell; the experiment intentionally preserves the author's evaluation choices.

The original anonymized credit-card dataset was collected through the Worldline and Universite Libre de Bruxelles Machine Learning Group collaboration, and is listed at [mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The Kaggle dataset API labels its license "Database: Open Database, Contents: Database Contents." Download uses the byte-verified mirror linked by the [official TensorFlow tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data). Dataset bytes and row-level predictions remain local and are not redistributed in Git.

## Additional community implementations

The community survey executes selected original sections from [Gabriel Preda's predictive models](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models), [Tushar Dobal's Isolation Forest notebook](https://www.kaggle.com/code/tushardobal/credit-card-fraud-detection-using-isolation-forest), and [Shivam Bansal's autoencoder notebook](https://www.kaggle.com/code/shivamb/semi-supervised-classification-using-autoencoders). Each notebook's metadata links the same Worldline/ULB dataset. References, versions, UTF-8 source hashes and selected code cells are pinned in `configs/kaggle_survey.json`. Kaggle's license pages identify Apache 2.0 for the Preda and Dobal notebooks; Bansal's license was not exposed by the retrieved source API/page. The downloaded original code is kept locally under ignored reports and is not redistributed in this repository. The runner and aggregate experiment reports are newly authored; original code attribution remains with the linked authors.

## Optional regularized boosting dependency

The new boosting experiment uses [XGBoost](https://github.com/dmlc/xgboost), an Apache-2.0 dependency pinned separately in `requirements-boosting.txt`. Its [PyPI distribution](https://pypi.org/project/xgboost/3.4.1/) and installed package retain upstream notices. No library source or binary is committed here. The experiment is newly authored and uses the [official parameter documentation](https://xgboost.readthedocs.io/en/stable/parameter.html); it does not copy a new external notebook.

## Additional pinned community recipe transfer

The new study independently implements the final preset LightGBM/feature-selection recipe from [Hugo Matalonga](https://www.kaggle.com/code/hmatalonga/credit-card-fraud-detection-with-lightgbm), version 8, and the previously excluded CatBoost section from [Gabriel Preda](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models), version 34. Both Kaggle pages identify Apache 2.0; a copy of that license is retained at `third_party/kaggle_credit_fraud/LICENSE`. Source hashes, cell scope and adaptations are recorded in `configs/external_recipe_transfer.json`; downloaded originals remain under ignored reports. Original authors retain attribution; no full-notebook execution claim is made for these independent recipe implementations.

Optional external libraries are [LightGBM 4.7.0](https://github.com/lightgbm-org/LightGBM/tree/v4.7.0), under its [MIT license](https://github.com/lightgbm-org/LightGBM/blob/v4.7.0/LICENSE), and [CatBoost 1.2.10](https://github.com/catboost/catboost/tree/v1.2.10), under its [Apache-2.0 license](https://github.com/catboost/catboost/blob/v1.2.10/LICENSE). Their installed distributions preserve notices; no library binary/source is redistributed in Git. Dependencies and graphing support are pinned in `requirements-external.txt`.
