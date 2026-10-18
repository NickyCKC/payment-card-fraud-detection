"""Check that coverage changes only the intended reference parameter."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
import unittest
import numpy as np

try:
    from scripts import run_forest_feature_coverage as subject
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class FeatureCoverageTests(unittest.TestCase):
    def test_only_split_coverage_changes_and_reference_remains_immutable(self):
        original = {'name': 'forest_time_cycle', 'kind': 'random_forest', 'smote': False, 'time_view': 'cycle',
            'period_seconds': 86400, 'params': {'n_estimators': 3, 'min_samples_leaf': 5,
                'class_weight': 'balanced', 'random_state': 42, 'n_jobs': 1}}
        before = copy.deepcopy(original)
        reference = {'identity': {'candidate_settings': [original]}}
        candidates = subject.candidates({'max_features': [.5, 1.0], 'reference_model': original['name']}, reference)
        self.assertEqual(original, before)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, 30))
        y = np.r_[np.zeros(50, dtype=int), np.ones(10, dtype=int)]
        for candidate, expected in zip(candidates, [15, 31]):
            params = candidate['params'].copy()
            params.pop('max_features')
            self.assertEqual(params, original['params'])
            self.assertEqual(candidate['time_view'], original['time_view'])
            model, metadata = subject.prior.fit_candidate(candidate, x, y, {})
            self.assertEqual(metadata['transformed_feature_count'], 31)
            self.assertTrue(all(tree.max_features_ == expected for tree in model.named_steps['classifier'].estimators_))

    def test_rejects_a_reference_with_changed_time_view(self):
        reference = {'identity': {'candidate_settings': [{'name': 'bad', 'kind': 'random_forest', 'smote': False,
            'time_view': 'drop', 'period_seconds': 86400, 'params': {'min_samples_leaf': 5}}]}}
        with self.assertRaises(ValueError):
            subject.candidates({'max_features': [.5, 1.0], 'reference_model': 'bad'}, reference)
