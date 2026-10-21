"""Check intended tree randomization, immutable reference settings and portable inference."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
from io import BytesIO
import unittest
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from scripts import run_extra_trees as subject


class ExtraTreesTests(unittest.TestCase):
    def test_real_fits_use_random_splitters_and_reproduce_after_serialization(self):
        reference = {'name': 'forest_time_cycle', 'kind': 'random_forest', 'smote': False,
            'time_view': 'cycle', 'period_seconds': 86400, 'params': {'n_estimators': 5,
                'min_samples_leaf': 5, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': 1}}
        before = copy.deepcopy(reference)
        candidates = subject.candidate_settings({'leaf_sizes': [1, 5]}, reference)
        self.assertEqual(reference, before)
        rng = np.random.default_rng(27)
        x = rng.normal(size=(80, 30))
        x[:, 0] = np.arange(80) * 1000
        y = np.r_[np.zeros(65, dtype=int), np.ones(15, dtype=int)]
        for candidate in candidates:
            model, metadata = subject.fit_candidate(candidate, x, y, {})
            classifier = model.named_steps['classifier']
            self.assertIsInstance(classifier, ExtraTreesClassifier)
            self.assertFalse(classifier.bootstrap)
            self.assertTrue(all(tree.splitter == 'random' for tree in classifier.estimators_))
            self.assertEqual(classifier.n_features_in_, 31)
            self.assertEqual(metadata['rows_after'], len(y))
            buffer = BytesIO()
            joblib.dump(model, buffer)
            buffer.seek(0)
            np.testing.assert_array_equal(joblib.load(buffer).predict_proba(x), model.predict_proba(x))

    def test_changed_reference_input_view_is_rejected(self):
        with self.assertRaises(ValueError):
            subject.candidate_settings({'leaf_sizes': [1, 5]}, {'time_view': 'drop'})
