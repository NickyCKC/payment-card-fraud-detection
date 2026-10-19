"""Source feature arithmetic, training-only selection, full-row fitting, and native populations."""
# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from imblearn.under_sampling import RandomUnderSampler
    from scripts.external_recipe_features import source_frame, HugoFeatureSelection
    from scripts import run_external_recipe_transfer as subject
    from scripts.reproduce_external_recipes import native_partitions
except ModuleNotFoundError:
    subject = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class ExternalRecipeTests(unittest.TestCase):
    def fixture(self):
        x = np.random.default_rng(42).normal(size=(120, 30))
        x[:, 0] = np.arange(120)
        x[:, -1] = np.arange(120)
        y = np.r_[np.zeros(100, dtype=int), np.ones(20, dtype=int)]
        return x, y

    def test_row_moments_match_source_mean_sample_std_and_skew(self):
        x = np.zeros((3, 30))
        x[0, 1:29] = np.arange(28)
        x[1, 1:29] = 7
        x[2, 28] = 28
        frame = source_frame(x)
        np.testing.assert_allclose(frame.V_mean, [13.5, 7, 1])
        np.testing.assert_allclose(frame.V_std, [np.std(np.arange(28), ddof=1), 0, np.sqrt(28)], rtol=1e-6)
        np.testing.assert_allclose(frame.V_skew, [0, 0, np.sqrt(28)], rtol=1e-6, atol=1e-6)
        self.assertTrue(all(dtype == np.float32 for dtype in frame.dtypes))
        self.assertEqual(x[0, 1], 0)

    def test_selector_matches_source_quartile_including_target_then_drops_target(self):
        x, y = self.fixture()
        selected = HugoFeatureSelection().fit(x, y)
        sampled, sampled_y = RandomUnderSampler(random_state=1).fit_resample(source_frame(x), y)
        sampled['Class'] = sampled_y
        correlations = sampled.corr(method='spearman').Class.abs().sort_values(ascending=False)
        expected = correlations[correlations >= correlations.quantile(.25)].drop('Class').index.tolist()
        self.assertEqual(selected.selected_columns_, expected)
        np.testing.assert_array_equal(selected.selection_class_counts_, [20, 20])
        self.assertEqual(len(selected.transform(x)), 120)

    def test_later_rows_cannot_change_selected_columns_or_training_sample(self):
        x, y = self.fixture()
        selector = HugoFeatureSelection().fit(x, y)
        before = selector.selected_columns_.copy()
        indices = selector.selection_indices_.copy()
        selector.transform(np.ones((5, 30)) * 10000)
        self.assertEqual(selector.selected_columns_, before)
        np.testing.assert_array_equal(selector.selection_indices_, indices)

    @unittest.skipUnless(importlib.util.find_spec('lightgbm'), 'Optional LightGBM not installed')
    def test_all_training_rows_fit_and_serialized_lightgbm_predictions_match(self):
        x, y = self.fixture()
        settings = {'hugo_params': {'n_estimators': 3, 'max_depth': 2, 'min_child_samples': 2,
            'random_state': 1, 'n_jobs': 2, 'verbosity': -1}}
        model, metadata = subject.fit_candidate({'kind': 'hugo_lightgbm'}, x, y, settings)
        self.assertEqual(metadata['rows_after'], 120)
        self.assertEqual(metadata['selection_frauds'], 20)
        self.assertEqual(metadata['selection_genuine'], 20)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(model, path)
            np.testing.assert_array_equal(joblib.load(path).predict_proba(x[:10]), model.predict_proba(x[:10]))

    @unittest.skipUnless(importlib.util.find_spec('catboost'), 'Optional CatBoost not installed')
    def test_catboost_wrapper_preserves_native_scores_and_single_thread_prediction(self):
        x, y = self.fixture()
        model, metadata = subject.fit_candidate({'kind': 'preda_catboost'}, x, y,
            {'preda_params': {'iterations': 3, 'depth': 2, 'random_seed': 2018,
                              'thread_count': 2, 'verbose': False, 'allow_writing_files': False}})
        np.testing.assert_array_equal(model.predict_proba(x[:10]), model.classifier.predict_proba(x[:10], thread_count=1))
        self.assertEqual(metadata['rows_after'], 120)

    def test_native_splits_preserve_stratification_and_disjoint_populations(self):
        labels = np.r_[np.zeros(950, dtype=int), np.ones(50, dtype=int)]
        parts = native_partitions(labels)
        h = parts['hugo_lightgbm']
        self.assertEqual(int(labels[h['evaluation']].sum()), 10)
        self.assertFalse(set(h['train']) & set(h['evaluation']))
        p = parts['preda_catboost']
        self.assertEqual([len(p[k]) for k in ['train', 'evaluation', 'unused_test']], [640, 160, 200])
        self.assertEqual(len(set(p['train']) | set(p['evaluation']) | set(p['unused_test'])), 1000)
