"""
Decision rule on top of the classifier: per-class weights on the predicted
probabilities, tuned for macro-F1.

class_weight="balanced" makes the classifier predict the delay classes far
more often than they happen (it is trained as if every class were a third of
the flights). The tuned weights pull that back: on the 2023-10..12 test months
macro-F1 went from 0.367 to 0.384 (newest 1M rows, same memory). The weights are tuned
on the newest month of the training rows, by a model that did not train on it,
so the test months never decide them.
"""

import itertools

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

# Weights tried for each delay class (on_time stays 1.0, only the ratios matter)
WEIGHT_GRID = np.round(np.arange(0.3, 1.501, 0.05), 2)


class ClassWeightedClassifier(ClassifierMixin, BaseEstimator):
    """
    `estimator` with its probabilities multiplied by `weights` ({class: weight},
    missing classes 1.0) before taking the most likely class. weights=None is
    the plain estimator.
    """

    def __init__(self, estimator, weights=None):
        self.estimator = estimator
        self.weights = weights

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def _weight_vector(self):
        weights = self.weights or {}
        return np.array([float(weights.get(c, 1.0)) for c in self.classes_])

    def predict_proba(self, X):
        proba = self.estimator_.predict_proba(X) * self._weight_vector()
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X):
        proba = self.estimator_.predict_proba(X) * self._weight_vector()
        return self.classes_[proba.argmax(axis=1)]


def macro_f1_codes(y_codes, pred_codes, n_classes):
    """Macro-F1 from integer codes (fast enough to call for every grid point)."""
    matrix = np.bincount(
        y_codes * n_classes + pred_codes, minlength=n_classes * n_classes
    ).reshape(n_classes, n_classes)
    tp = np.diag(matrix)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    return float(np.mean(2 * tp / np.maximum(denominator, 1)))


def tune_weights(proba, y_true, classes, fixed_class, grid=WEIGHT_GRID):
    """
    Weights ({class: weight}) that maximise macro-F1 of argmax(proba * weights)
    on (proba, y_true). `fixed_class` keeps weight 1.0; the others go through
    `grid`. Returns (weights, macro_f1); ties keep the first (smallest) weights.
    """
    classes = list(classes)
    lookup = {c: i for i, c in enumerate(classes)}
    y_codes = np.array([lookup[c] for c in y_true])
    free = [c for c in classes if c != fixed_class]
    best_f1, best = -1.0, None
    for combo in itertools.product(grid, repeat=len(free)):
        weights = {fixed_class: 1.0, **dict(zip(free, combo))}
        vector = np.array([weights[c] for c in classes])
        f1 = macro_f1_codes(y_codes, (proba * vector).argmax(axis=1), len(classes))
        if f1 > best_f1:
            best_f1, best = f1, weights
    return {c: float(w) for c, w in best.items()}, best_f1
