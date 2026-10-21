"""Check unweighted real-tree fitting, preserved preprocessing and reload consistency."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
from io import BytesIO
import unittest
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from scripts import run_unweighted_forest as subject


class UnweightedForestTests(unittest.TestCase):
    def test_fitted_trees_use_equal_costs_and_preserve_original_reference(self):
        reference = {'name': 'forest_time_cycle', 'kind': 'random_forest', 'smote': False,
            'time_view': 'cycle', 'period_seconds': 86400, 'params': {'n_estimators': 5,
                'min_samples_leaf': 5, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': 1}}
        before = copy.deepcopy(reference)
        candidates = subject.candidate_settings({'leaf_sizes': [1, 5]}, reference)
        self.assertEqual(before, reference)
        rng = np.random.default_rng(231)
        x = rng.normal(size=(80, 30))
        y = np.r_[np.zeros(65, dtype=int), np.ones(15, dtype=int)]
        for candidate in candidates:
            model, metadata = subject.fit_candidate(candidate, x, y, {})
            classifier = model.named_steps['classifier']
            self.assertIsInstance(classifier, RandomForestClassifier)
            self.assertIsNone(classifier.class_weight)
            self.assertTrue(classifier.bootstrap)
            self.assertEqual(metadata['rows_after'], len(y))
            self.assertEqual(classifier.n_features_in_, 31)
            for tree, indices in zip(classifier.estimators_, classifier.estimators_samples_):
                # The tree's root class frequencies match its ordinary bootstrap draw,
                # with no balanced-class adjustment or synthetic samples.
                expected = np.bincount(y[indices], minlength=2) / len(indices)
                np.testing.assert_allclose(tree.tree_.value[0, 0], expected)
            buffer = BytesIO()
            joblib.dump(model, buffer)
            buffer.seek(0)
            np.testing.assert_array_equal(joblib.load(buffer).predict_proba(x), model.predict_proba(x))

    def test_changed_input_view_is_rejected(self):
        with self.assertRaises(ValueError):
            subject.candidate_settings({'leaf_sizes': [1, 5]}, {'time_view': 'drop'})
