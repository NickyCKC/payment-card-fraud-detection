"""Preserved reference columns and unbiased, training-independent moment arithmetic."""
# SPDX-License-Identifier: GPL-3.0-only
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scripts.moment_features import MomentFeatures
from scripts.time_representation import TimeViewTransformer


class MomentFeatureTests(unittest.TestCase):
    def test_original_31_columns_and_raw_amount_are_unchanged(self):
        x = np.random.default_rng(42).normal(size=(20, 30))
        x[:, 0] = np.arange(20) * 10000
        expected = TimeViewTransformer('cycle').fit_transform(x)
        for mode, size in [('std', 32), ('all', 34)]:
            actual = MomentFeatures(mode).fit_transform(x)
            np.testing.assert_array_equal(actual[:, :31], expected)
            self.assertEqual(actual.shape, (20, size))

    def test_moments_match_pandas_including_asymmetric_and_constant_rows(self):
        x = np.random.default_rng(1).normal(size=(20, 30))
        x[0, 1:29] = 7
        x[1, 1:29] = 0
        x[1, 28] = 28
        frame = pd.DataFrame(x[:, 1:29])
        expected = np.column_stack([frame.mean(axis=1), frame.std(axis=1), frame.skew(axis=1)])
        actual = MomentFeatures('all').fit_transform(x)[:, 31:]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_later_values_do_not_change_previous_predictions_and_serialization(self):
        x = np.random.default_rng(7).normal(size=(20, 30))
        model = MomentFeatures('all').fit(x)
        before = model.transform(x)
        model.transform(x * 100)
        np.testing.assert_array_equal(model.transform(x), before)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'features.joblib'
            joblib.dump(model, path)
            np.testing.assert_array_equal(joblib.load(path).transform(x), before)
