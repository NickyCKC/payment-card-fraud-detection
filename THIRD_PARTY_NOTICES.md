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
