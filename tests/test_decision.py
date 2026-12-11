import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.models.decision import ClassWeightedClassifier, macro_f1_codes, tune_weights

CLASSES = np.array(["moderate_delay", "on_time", "severe_delay"])


def toy_data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = np.where(X["a"] > 1.0, "severe_delay", "on_time")
    y = np.where((X["a"] > 0.3) & (X["a"] <= 1.0), "moderate_delay", y)
    return X, y


def test_no_weights_is_the_plain_classifier():
    X, y = toy_data()
    plain = LogisticRegression(max_iter=500).fit(X, y)
    wrapped = ClassWeightedClassifier(LogisticRegression(max_iter=500)).fit(X, y)
    assert list(wrapped.classes_) == list(plain.classes_)
    assert (wrapped.predict(X) == plain.predict(X)).all()
    np.testing.assert_allclose(wrapped.predict_proba(X), plain.predict_proba(X))


def test_weights_shift_the_predictions_and_proba_sums_to_one():
    X, y = toy_data()
    base = ClassWeightedClassifier(LogisticRegression(max_iter=500)).fit(X, y)
    fewer = ClassWeightedClassifier(
        LogisticRegression(max_iter=500), {"severe_delay": 0.01}
    ).fit(X, y)
    assert (fewer.predict(X) == "severe_delay").sum() < (
        base.predict(X) == "severe_delay"
    ).sum()
    np.testing.assert_allclose(fewer.predict_proba(X).sum(axis=1), 1.0)


def test_macro_f1_codes_matches_sklearn():
    rng = np.random.default_rng(1)
    y, pred = rng.integers(0, 3, 500), rng.integers(0, 3, 500)
    assert np.isclose(macro_f1_codes(y, pred, 3), f1_score(y, pred, average="macro"))


def test_tune_weights_fixes_an_overconfident_class():
    # The model over-predicts severe_delay: tuning must turn its weight down
    rng = np.random.default_rng(2)
    y = rng.choice(CLASSES, size=4000, p=[0.15, 0.75, 0.10])
    proba = np.full((len(y), 3), 0.2)
    proba[np.arange(len(y)), list(map(list(CLASSES).index, y))] = 0.5
    proba[:, 2] += 0.35  # severe_delay looks likely everywhere
    proba /= proba.sum(axis=1, keepdims=True)
    weights, f1 = tune_weights(proba, y, CLASSES, fixed_class="on_time")
    assert weights["on_time"] == 1.0
    assert weights["severe_delay"] < 1.0
    plain = f1_score(y, CLASSES[proba.argmax(axis=1)], average="macro")
    assert f1 > plain
