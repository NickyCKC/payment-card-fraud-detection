"""Append within-payment PCA moments while preserving the existing daily-phase inputs."""
# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from scripts.time_representation import TimeViewTransformer


class MomentFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, mode='std'):
        self.mode = mode

    def fit(self, X, y=None):
        if self.mode not in ['std', 'all']:
            raise ValueError('Expected std or all moment features')
        self.base_ = TimeViewTransformer('cycle', 86400).fit(X)
        self.n_features_in_ = 30
        return self

    def transform(self, X):
        check_is_fitted(self, 'base_')
        original = self.base_.transform(X)
        components = np.asarray(X, dtype=np.float64)[:, 1:29]
        std = np.std(components, axis=1, ddof=1)
        if self.mode == 'std':
            added = std[:, None]
        else:
            mean = np.mean(components, axis=1)
            centered = components - mean[:, None]
            second = np.mean(centered ** 2, axis=1)
            third = np.mean(centered ** 3, axis=1)
            skew = np.zeros(len(components), dtype=np.float64)
            nonconstant = second > 0
            n = components.shape[1]
            skew[nonconstant] = (np.sqrt(n * (n - 1)) / (n - 2) * third[nonconstant] /
                                 second[nonconstant] ** 1.5)
            added = np.column_stack([mean, std, skew])
        result = np.column_stack([original, added])
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite derived moment')
        return result
