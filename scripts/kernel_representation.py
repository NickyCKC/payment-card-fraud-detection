"""Training-only RBF landmarks with optional class-balanced coverage."""
# SPDX-License-Identifier: GPL-3.0-only
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.kernel_approximation import Nystroem
from sklearn.utils.validation import check_array, check_is_fitted


class LandmarkKernel(TransformerMixin, BaseEstimator):
    """Nyström RBF map; labels may select basis rows only during training."""
    def __init__(self, selection='random', n_components=512, gamma=1/29, random_state=42):
        self.selection = selection
        self.n_components = n_components
        self.gamma = gamma
        self.random_state = random_state

    def fit(self, X, y):
        matrix = check_array(X, dtype=np.float64)
        labels = np.asarray(y)
        if (labels.shape != (len(matrix),) or not np.isin(labels, [0, 1]).all() or
                set(np.unique(labels)) != {0, 1} or self.selection not in ['random', 'balanced'] or
                not isinstance(self.n_components, int) or self.n_components < 2 or
                self.n_components % 2 or not np.isfinite(self.gamma) or self.gamma <= 0):
            raise ValueError('Require aligned binary labels, even component budget, positive gamma, and known selection')
        self.n_features_in_ = matrix.shape[1]
        if self.selection == 'random':
            self.kernel_ = Nystroem(kernel='rbf', gamma=self.gamma, n_components=min(self.n_components, len(matrix)),
                random_state=self.random_state, n_jobs=1).fit(matrix)
            self.training_landmark_indices_ = self.kernel_.component_indices_.copy()
        else:
            rng = np.random.RandomState(self.random_state)
            # Do not fill an underfull fraud quota with more genuine rows: preserve the declared balance cap.
            selected = [rng.choice(np.flatnonzero(labels == label),
                size=min(self.n_components // 2, int(np.sum(labels == label))), replace=False) for label in [0, 1]]
            indices = np.concatenate(selected)
            self.kernel_ = Nystroem(kernel='rbf', gamma=self.gamma, n_components=len(indices),
                random_state=self.random_state, n_jobs=1).fit(matrix[indices])
            self.training_landmark_indices_ = indices[self.kernel_.component_indices_]
        self.landmark_class_counts_ = np.bincount(labels[self.training_landmark_indices_].astype(int), minlength=2)
        return self

    def transform(self, X):
        check_is_fitted(self, 'kernel_')
        matrix = check_array(X, dtype=np.float64)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError('Kernel feature count changed')
        return self.kernel_.transform(matrix)
