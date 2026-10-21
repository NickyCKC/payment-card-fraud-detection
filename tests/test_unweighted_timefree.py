"""Check time invariance and unweighted fitted inference without mutating the comparator."""
# SPDX-License-Identifier: GPL-3.0-only
import copy
from io import BytesIO
import unittest
import joblib
import numpy as np
from scripts import run_unweighted_timefree as subject


class UnweightedTimefreeTests(unittest.TestCase):
    def test_time_changes_cannot_affect_transforms_or_reloaded_predictions(self):
        reference = {'name': 'forest_time_drop', 'kind': 'random_forest', 'smote': False,
            'time_view': 'drop', 'period_seconds': 86400, 'params': {'n_estimators': 5,
                'min_samples_leaf': 5, 'class_weight': 'balanced', 'random_state': 42, 'n_jobs': 1}}
        before = copy.deepcopy(reference)
        candidates = subject.candidate_settings({'leaf_sizes': [1, 5]}, reference)
        self.assertEqual(reference, before)
        rng = np.random.default_rng(337)
        x = rng.normal(size=(80, 30))
        y = np.r_[np.zeros(65, dtype=int), np.ones(15, dtype=int)]
        changed = x.copy()
        changed[:, 0] = rng.uniform(1e5, 1e8, len(x))
        for candidate in candidates:
            model, metadata = subject.fit_candidate(candidate, x, y, {})
            np.testing.assert_array_equal(model.named_steps['time_view'].transform(changed), x[:, 1:])
            np.testing.assert_array_equal(model.predict_proba(x), model.predict_proba(changed))
            self.assertEqual(metadata['feature_count'], 29)
            self.assertIsNone(model.named_steps['classifier'].class_weight)
            self.assertTrue(model.named_steps['classifier'].bootstrap)
            buffer = BytesIO()
            joblib.dump(model, buffer)
            buffer.seek(0)
            np.testing.assert_array_equal(joblib.load(buffer).predict_proba(changed), model.predict_proba(x))

    def test_a_phase_comparator_is_rejected(self):
        with self.assertRaises(ValueError):
            subject.candidate_settings({'leaf_sizes': [1, 5]}, {'time_view': 'cycle'})
