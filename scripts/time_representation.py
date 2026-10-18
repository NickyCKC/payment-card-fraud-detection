"""Stateless elapsed-time alternatives for the fixed forest comparison."""
# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

INPUT_COLUMNS = ['Time', *[f'V{i}' for i in range(1, 29)], 'Amount']


class TimeViewTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, mode='drop', period_seconds=86400):
        self.mode = mode
        self.period_seconds = period_seconds

    def _values(self, values):
        if hasattr(values, 'columns') and list(values.columns) != INPUT_COLUMNS:
            raise ValueError('Unexpected input column order')
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != 30 or not np.isfinite(matrix).all():
            raise ValueError('Expected 30 ordered finite features')
        if self.mode not in {'drop', 'cycle'} or not np.isfinite(self.period_seconds) or self.period_seconds <= 0:
            raise ValueError('Invalid elapsed-time view')
        return matrix

    def fit(self, X, y=None):
        self._values(X)
        self.n_features_in_ = 30
        return self

    def transform(self, X):
        check_is_fitted(self, 'n_features_in_')
        matrix = self._values(X)
        pattern = matrix[:, 1:].copy()
        if self.mode == 'drop':
            return pattern
        phase = 2 * np.pi * np.remainder(matrix[:, 0], self.period_seconds) / self.period_seconds
        return np.column_stack([pattern, np.sin(phase), np.cos(phase)])
