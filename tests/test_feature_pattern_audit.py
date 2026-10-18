"""Conflicting labels, training-only scaling, nearest-class indices and distance cohorts."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
import pandas as pd

try:
    from scripts import audit_feature_patterns as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class FeaturePatternAuditTests(unittest.TestCase):
    def test_exact_conflicts_depend_on_feature_set_without_using_target_as_feature(self):
        frame = pd.DataFrame({'Time': [0., 1., 2.], 'V1': [.1, .1, .9], 'Amount': [10., 10., 20.], 'Class': [0, 1, 1]})
        full, _ = subject.exact_groups(frame, ['Time', 'V1', 'Amount'])
        patterns, codes = subject.exact_groups(frame, ['V1', 'Amount'])
        self.assertEqual(full['conflicting_patterns'], 0)
        self.assertEqual(patterns['conflicting_patterns'], 1)
        self.assertEqual(patterns['conflicting_transactions'], 2)
        self.assertEqual(patterns['frauds_in_conflicts'], 1)
        self.assertEqual(codes[0], codes[1])
        with self.assertRaises(ValueError):
            subject.exact_groups(frame, ['Amount', 'Class'])

    def test_scaler_fits_training_only_and_neighbors_refer_to_training_rows(self):
        x = np.array([[0.], [1.], [9.], [10.]])
        y = np.array([0, 0, 1, 1])
        queries = np.array([[.2], [9.8], [1000.]])
        scaler, result = subject.nearest_classes(x, y, queries, 1)
        self.assertEqual(scaler.mean_[0], 5.)
        self.assertEqual(result['genuine']['training_position'][0], 0)
        self.assertEqual(result['fraud']['training_position'][1], 3)
        self.assertLess(result['genuine']['distance'][0], result['fraud']['distance'][0])
        self.assertLess(result['fraud']['distance'][1], result['genuine']['distance'][1])

    def test_distance_cohorts_are_exhaustive_including_ties_and_zero_denominators(self):
        result = subject.distance_summary(np.array([1., 2., 3., 0.]), np.array([2., 2., 2., 0.]), 1e-10)
        self.assertEqual(result['closer_to_training_fraud'], 1)
        self.assertEqual(result['closer_to_training_genuine'], 1)
        self.assertEqual(result['distance_ties'], 2)
        self.assertEqual(result['frauds'], 4)
        self.assertEqual(result['median_fraud_to_genuine_distance_ratio'], 1.)
        empty = subject.distance_summary(np.array([]), np.array([]), 1e-10)
        self.assertIsNone(empty['median_fraud_to_genuine_distance_ratio'])

    def test_neighbor_lookup_rejects_invalid_training_labels(self):
        with self.assertRaises(ValueError):
            subject.nearest_classes(np.zeros((2, 1)), np.array([0, 0]), np.ones((1, 1)), 1)


if __name__ == '__main__':
    unittest.main()
