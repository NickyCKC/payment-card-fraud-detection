"""Training-only imbalance weights and fixed-budget boosting fit checks."""
# SPDX-License-Identifier: GPL-3.0-only
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    from scripts import run_regularized_boosting as subject
except ModuleNotFoundError:
    subject = None
try:
    import xgboost
except ModuleNotFoundError:
    xgboost = None


@unittest.skipIf(subject is None, 'Optional experiment dependencies not installed')
class RegularizedBoostingTests(unittest.TestCase):
    def test_weight_uses_only_supplied_training_labels(self):
        labels = np.array([0] * 8 + [1] * 2)
        self.assertEqual(subject.class_weight(labels, 'training_negative_positive_ratio'), 4)
        self.assertEqual(subject.class_weight(labels, 'none'), 1)

    def test_weight_rejects_nonbinary_or_single_class_labels(self):
        for labels in [np.array([0, 0]), np.array([1, 2])]:
            with self.assertRaises(ValueError):
                subject.class_weight(labels, 'training_negative_positive_ratio')
        with self.assertRaises(ValueError):
            subject.class_weight(np.array([0, 1]), 'unspecified')

    @unittest.skipIf(xgboost is None, 'Optional XGBoost dependency not installed')
    def test_fit_cannot_use_validation_or_evaluation_rows_for_early_stopping(self):
        x = np.arange(20, dtype=float).reshape(10, 2)
        y = np.array([0] * 8 + [1] * 2)
        candidate = {'kind': 'xgboost', 'weighting': 'training_negative_positive_ratio',
                     'params': {'n_estimators': 2, 'n_jobs': 4}}
        model = Mock()
        with patch.object(xgboost, 'XGBClassifier', return_value=model) as constructor:
            _, report = subject.fit_candidate(candidate, x, y, {})
        self.assertEqual(constructor.call_args.kwargs['scale_pos_weight'], 4)
        np.testing.assert_array_equal(model.fit.call_args.args[0], x)
        np.testing.assert_array_equal(model.fit.call_args.args[1], y)
        self.assertEqual(model.fit.call_args.kwargs, {})
        model.set_params.assert_called_once_with(n_jobs=1)
        self.assertEqual(report['rows_after'], len(y))

    @unittest.skipIf(xgboost is None, 'Optional XGBoost dependency not installed')
    def test_manual_weight_in_params_is_rejected(self):
        candidate = {'kind': 'xgboost', 'weighting': 'none', 'params': {'scale_pos_weight': 123}}
        with self.assertRaises(ValueError):
            subject.fit_candidate(candidate, np.zeros((2, 1)), np.array([0, 1]), {})


if __name__ == '__main__':
    unittest.main()
