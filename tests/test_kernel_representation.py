"""Training-only landmark selection, reference equivalence, and persisted predictions."""
# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.kernel_approximation import Nystroem

try:
    from scripts.kernel_representation import LandmarkKernel
    from scripts import run_kernel_classifiers as runner
except ModuleNotFoundError:
    runner = None


@unittest.skipIf(runner is None, 'Optional experiment dependencies not installed')
class KernelRepresentationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.RandomState(7).normal(size=(80, 4))
        self.y = np.r_[np.zeros(75, dtype=int), np.ones(5, dtype=int)]

    def test_balanced_basis_respects_rare_class_quota_and_training_row_identity(self):
        kernel = LandmarkKernel('balanced', n_components=16).fit(self.x, self.y)
        np.testing.assert_array_equal(kernel.landmark_class_counts_, [8, 5])
        indices = kernel.training_landmark_indices_
        self.assertEqual(len(np.unique(indices)), 13)
        np.testing.assert_array_equal(kernel.kernel_.components_, self.x[indices])
        np.testing.assert_array_equal(np.sort(indices[self.y[indices] == 1]), np.arange(75, 80))

    def test_random_basis_exactly_matches_standard_nystroem(self):
        kernel = LandmarkKernel('random', n_components=16).fit(self.x, self.y)
        reference = Nystroem(kernel='rbf', gamma=1/29, n_components=16, random_state=42, n_jobs=1).fit(self.x)
        np.testing.assert_array_equal(kernel.training_landmark_indices_, reference.component_indices_)
        np.testing.assert_array_equal(kernel.transform(self.x), reference.transform(self.x))

    def test_later_transform_cannot_change_training_basis(self):
        kernel = LandmarkKernel('balanced', n_components=16).fit(self.x, self.y)
        components = kernel.kernel_.components_.copy()
        before = kernel.transform(self.x[:2])
        kernel.transform(np.full((10, 4), 1000.0))
        np.testing.assert_array_equal(kernel.kernel_.components_, components)
        np.testing.assert_array_equal(kernel.transform(self.x[:2]), before)

    def test_pipeline_uses_training_scaler_and_restores_identical_predictions(self):
        x = np.random.RandomState(42).normal(size=(80, 30))
        x[:, -1] = np.arange(80)
        settings = {'kernel_params': {'n_components': 16, 'gamma': 1/29, 'random_state': 42},
            'classifier_params': {'C': 1, 'class_weight': 'balanced', 'solver': 'lbfgs', 'max_iter': 1000, 'random_state': 42}}
        model, metadata = runner.fit_candidate({'kind': 'nystroem_logistic', 'selection': 'balanced'}, x, self.y, settings)
        expected_mean = np.c_[x[:, 1:-1], np.log1p(x[:, -1])].mean(axis=0)
        np.testing.assert_allclose(model.named_steps['scale'].mean_, expected_mean)
        self.assertEqual((metadata['landmark_genuine'], metadata['landmark_frauds']), (8, 5))
        scores = model.predict_proba(x[:3])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.joblib'
            joblib.dump(model, path)
            np.testing.assert_array_equal(joblib.load(path).predict_proba(x[:3]), scores)

    def test_rejects_invalid_landmark_protocol_and_feature_count(self):
        for kwargs in [{'selection': 'unknown'}, {'n_components': 3}, {'gamma': 0}]:
            with self.assertRaises(ValueError):
                LandmarkKernel(**kwargs).fit(self.x, self.y)
        with self.assertRaises(ValueError):
            LandmarkKernel().fit(self.x, np.zeros(len(self.x)))
        kernel = LandmarkKernel(n_components=16).fit(self.x, self.y)
        with self.assertRaises(ValueError):
            kernel.transform(np.zeros((1, 3)))
