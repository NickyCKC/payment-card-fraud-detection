"""Training-pipeline transformer for payment-pattern classifiers."""
# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

INPUT_COLUMNS = ['Time', *[f'V{i}' for i in range(1, 29)], 'Amount']


class PaymentPatternTransformer(TransformerMixin, BaseEstimator):
    """Drop absolute elapsed time and log-transform nonnegative transaction amount."""
    def _values(self, values):
        if hasattr(values, 'columns') and list(values.columns) != INPUT_COLUMNS:
            raise ValueError('Unexpected input column order')
        matrix = np.asarray(values, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(INPUT_COLUMNS) or not np.isfinite(matrix).all():
            raise ValueError('Expected the 30 original finite numeric features')
        if (matrix[:, -1] < 0).any():
            raise ValueError('Amount must be nonnegative')
        return matrix

    def fit(self, X, y=None):
        self._values(X)
        self.n_features_in_ = len(INPUT_COLUMNS)
        return self

    def transform(self, X):
        check_is_fitted(self, 'n_features_in_')
        matrix = self._values(X)
        result = matrix[:, 1:].copy()
        result[:, -1] = np.log1p(result[:, -1])
        return result
