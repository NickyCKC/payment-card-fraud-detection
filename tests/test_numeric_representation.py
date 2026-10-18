"""Feature/label exclusion, training-only preprocessing, weighting, and serialized prediction."""
# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from scripts import numeric_representation as representation
    from scripts import run_pattern_classifiers as runner
except ModuleNotFoundError:
    representation = runner = None


@unittest.skipIf(representation is None, 'Optional experiment dependencies not installed')
class NumericRepresentationTests(unittest.TestCase):
    def test_time_is_dropped_amount_is_logged_and_source_is_not_modified(self):
        matrix = np.arange(60, dtype=float).reshape(2, 30)
        original = matrix.copy()
        transformer = representation.PaymentPatternTransformer().fit(matrix)
        output = transformer.transform(matrix)
        np.testing.assert_array_equal(matrix, original)
        np.testing.assert_array_equal(output[:, :-1], matrix[:, 1:-1])
        np.testing.assert_allclose(output[:, -1], np.log1p(matrix[:, -1]))
        altered = matrix.copy()
        altered[:, 0] = 10000
        np.testing.assert_array_equal(transformer.transform(altered), output)

    def test_unexpected_columns_or_target_column_are_rejected(self):
        transformer = representation.PaymentPatternTransformer()
        with self.assertRaises(ValueError):
            transformer.fit(np.zeros((2, 31)))
        frame = pd.DataFrame(np.zeros((2, 30)), columns=representation.INPUT_COLUMNS[::-1])
        with self.assertRaises(ValueError):
            transformer.fit(frame)

    def test_nonfinite_values_and_negative_amount_are_rejected(self):
        for bad in [-1., np.nan, np.inf]:
            matrix = np.zeros((2, 30))
            matrix[0, -1] = bad
            with self.assertRaises(ValueError):
                representation.PaymentPatternTransformer().fit(matrix)

    def test_class_weights_have_equal_total_mass_and_training_mean_one(self):
        labels = np.array([0] * 8 + [1] * 2)
        weights = runner.balanced_weights(labels)
        self.assertAlmostEqual(weights.mean(), 1)
        self.assertAlmostEqual(weights[labels == 0].sum(), weights[labels == 1].sum())
        with self.assertRaises(ValueError):
            runner.balanced_weights(np.zeros(10))

    def test_logistic_pipeline_scales_training_only_and_serializes(self):
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(40, 30))
        matrix[:, -1] = rng.uniform(0, 10, size=40)
        y = np.arange(40) % 2
        candidate = {'kind': 'logistic', 'params': {'max_iter': 1000, 'class_weight': 'balanced', 'random_state': 42}}
        model, report = runner.fit_candidate(candidate, matrix, y, {})
        expected = representation.PaymentPatternTransformer().fit_transform(matrix).mean(axis=0)
        np.testing.assert_allclose(model.named_steps['scale'].mean_, expected)
        before = model.named_steps['scale'].mean_.copy()
        query = matrix[:3].copy()
        query[:, 1] = 100000
        model.predict_proba(query)
        np.testing.assert_array_equal(before, model.named_steps['scale'].mean_)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(model, path)
            np.testing.assert_array_equal(model.predict_proba(query), joblib.load(path).predict_proba(query))
        self.assertEqual(report['pattern_features'], 29)

    def test_neural_pipeline_uses_fixed_training_budget_and_records_warning(self):
        rng = np.random.default_rng(42)
        matrix = rng.normal(size=(40, 30))
        matrix[:, -1] = rng.uniform(0, 10, size=40)
        labels = np.array([0] * 30 + [1] * 10)
        candidate = {'kind': 'mlp', 'params': {'hidden_layer_sizes': [4], 'max_iter': 2, 'batch_size': 20,
            'early_stopping': False, 'tol': 0, 'n_iter_no_change': 3, 'random_state': 42}}
        model, report = runner.fit_candidate(candidate, matrix, labels, {})
        self.assertEqual(report['iterations'], 2)
        self.assertEqual(len(report['training_loss_curve']), 2)
        self.assertTrue(report['warnings'])
        self.assertTrue(np.isfinite(model.predict_proba(matrix)).all())


if __name__ == '__main__':
    unittest.main()
