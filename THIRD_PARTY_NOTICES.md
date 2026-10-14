# Third-party notices

The simulator in `third_party/handbook/simulator.py` is derived from the code in the Fraud Detection Handbook's `Chapter_3_GettingStarted/SimulatedDataset.ipynb` at commit `81cf7d1714bb7b2f5b496407d9055d91dc68dc25`.

- Source: https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook
- Code license: GNU General Public License, version 3. The full upstream notice and license are preserved in `third_party/handbook/LICENSE` and the project `LICENSE`.
- Adaptations: extract the six simulator functions, replace the dataset's group application with per-customer concatenation for pandas 3 compatibility, and pass the requested start date to transaction generation.
- Provenance and file hashes: `third_party/handbook/provenance.json`.
- Refresh command: `python scripts/vendor_simulator.py`. This downloads the pinned source and license, extracts functions without executing notebook cells, and regenerates provenance.

Project documentation is newly written. The handbook's prose is not copied into this repository.
