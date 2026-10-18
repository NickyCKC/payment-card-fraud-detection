"""Elapsed-time ablation invariants, periodic encoding, and saved-pipeline equivalence."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from scripts import time_representation as representation
    from scripts import run_forest_time_views as runner
except ModuleNotFoundError:
    representation = runner = None


@unittest.skipIf(representation is None, 'Optional experiment dependencies not installed')
class TimeRepresentationTests(unittest.TestCase):
    def test_drop_preserves_all_pattern_inputs_and_does_not_modify_source(self):
        x = np.arange(90, dtype=float).reshape(3, 30)
        original = x.copy()
        transform = representation.TimeViewTransformer('drop').fit(x)
        np.testing.assert_array_equal(transform.transform(x), x[:, 1:])
        changed = x.copy()
        changed[:, 0] += 999999
        np.testing.assert_array_equal(transform.transform(x), transform.transform(changed))
        np.testing.assert_array_equal(x, original)

    def test_cycle_repeats_after_a_day_and_retains_raw_amount(self):
        x = np.zeros((5, 30))
        x[:, 0] = [0, 21600, 43200, 64800, 86400]
        x[:, -1] = [0, 1, 10, 100, 1000]
        transform = representation.TimeViewTransformer('cycle').fit(x)
        values = transform.transform(x)
        self.assertEqual(values.shape, (5, 31))
        np.testing.assert_array_equal(values[:, :29], x[:, 1:])
        np.testing.assert_allclose(values[:, -2:], [[0, 1], [1, 0], [0, -1], [-1, 0], [0, 1]], atol=1e-14)
        shifted = x.copy()
        shifted[:, 0] += 86400
        np.testing.assert_allclose(values, transform.transform(shifted), atol=1e-14)

    def test_invalid_feature_order_mode_and_period_are_rejected(self):
        x = np.zeros((2, 30))
        for transformer in [representation.TimeViewTransformer('unknown'), representation.TimeViewTransformer('cycle', 0)]:
            with self.assertRaises(ValueError):
                transformer.fit(x)
        frame = pd.DataFrame(x, columns=representation.INPUT_COLUMNS[::-1])
        with self.assertRaises(ValueError):
            representation.TimeViewTransformer().fit(frame)

    def test_candidates_preserve_forest_params_and_pipeline_serializes(self):
        params = {'n_estimators': 3, 'min_samples_leaf': 5, 'class_weight': 'balanced', 'n_jobs': 1, 'random_state': 42}
        reference = {'identity': {'candidate_settings': [{'name': 'forest_leaf_5', 'kind': 'random_forest', 'smote': False, 'params': params}]}}
        before = copy.deepcopy(reference)
        protocol = {'time_views': ['drop', 'cycle'], 'period_seconds': 86400, 'reference_model': 'forest_leaf_5'}
        candidates = runner.candidates(protocol, reference)
        self.assertEqual(reference, before)
        rng = np.random.default_rng(42)
        x, labels = rng.normal(size=(40, 30)), np.arange(40) % 2
        for candidate in candidates:
            self.assertEqual(candidate['params'], params)
            model, meta = runner.fit_candidate(candidate, x, labels, {})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'model.joblib'
                joblib.dump(model, path)
                np.testing.assert_array_equal(model.predict_proba(x), joblib.load(path).predict_proba(x))
            self.assertEqual(meta['transformed_feature_count'], 29 if candidate['time_view'] == 'drop' else 31)


if __name__ == '__main__':
    unittest.main()
