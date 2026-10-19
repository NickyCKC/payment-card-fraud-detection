"""Independent implementation of the training-only feature recipe attributed to Hugo Matalonga."""
# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from scripts.time_representation import INPUT_COLUMNS


def source_frame(values):
    if hasattr(values, 'columns') and list(values.columns) != INPUT_COLUMNS:
        raise ValueError('Unexpected original input order')
    matrix = np.asarray(values, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != 30 or not np.isfinite(matrix).all():
        raise ValueError('Expected 30 finite original numeric inputs')
    frame = pd.DataFrame(matrix, columns=INPUT_COLUMNS)
    components = frame[[f'V{i}' for i in range(1, 29)]]
    frame['V_mean'] = components.mean(axis=1)
    frame['V_std'] = components.std(axis=1)
    frame['V_skew'] = components.skew(axis=1)
    return frame


class HugoFeatureSelection(TransformerMixin, BaseEstimator):
    """Undersampling selects columns only; the downstream fit keeps all training rows."""
    def __init__(self, random_state=1):
        self.random_state = random_state

    def fit(self, X, y):
        frame = source_frame(X)
        labels = np.asarray(y)
        if labels.shape != (len(frame),) or set(np.unique(labels)) != {0, 1}:
            raise ValueError('Require aligned binary training labels')
        sampler = RandomUnderSampler(random_state=self.random_state)
        sampled, sample_labels = sampler.fit_resample(frame, labels)
        sampled = sampled.copy()
        sampled['Class'] = sample_labels
        correlations = sampled.corr(method='spearman')['Class'].abs().sort_values(ascending=False)
        self.correlation_cutoff_ = float(correlations.quantile(.25))
        self.selected_columns_ = [name for name in correlations[correlations >= self.correlation_cutoff_].index if name != 'Class']
        if not self.selected_columns_:
            raise ValueError('No finite feature correlations selected')
        self.selection_indices_ = sampler.sample_indices_.copy()
        self.selection_class_counts_ = np.bincount(sample_labels.astype(int), minlength=2)
        self.n_features_in_ = 30
        return self

    def transform(self, X):
        check_is_fitted(self, 'selected_columns_')
        return source_frame(X)[self.selected_columns_]
