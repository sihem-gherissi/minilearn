"""Tests for DecisionTreeClassifier and DecisionTreeRegressor."""

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier as SklearnDTC
from sklearn.tree import DecisionTreeRegressor as SklearnDTR

from minilearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_decision_tree_classifier_matches_sklearn(criterion: str) -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = ((X[:, 0] > 0.0) ^ (X[:, 1] > 0.0)).astype(int)

    clf = DecisionTreeClassifier(criterion=criterion, max_depth=6, random_state=0)
    assert clf.fit(X, y) is clf

    sk = SklearnDTC(criterion=criterion, max_depth=6, random_state=0).fit(X, y)
    assert clf.score(X, y) >= 0.90
    assert abs(clf.score(X, y) - sk.score(X, y)) <= 0.10
    probs = clf.predict_proba(X)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0)


def test_decision_tree_regressor_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(-3.0, 3.0, size=(120, 1))
    y = np.sin(X[:, 0]) + 0.05 * rng.normal(size=120)

    reg = DecisionTreeRegressor(max_depth=5, random_state=1)
    assert reg.fit(X, y) is reg

    sk = SklearnDTR(max_depth=5, random_state=1).fit(X, y)
    assert reg.score(X, y) > 0.9
    np.testing.assert_allclose(reg.predict(X), sk.predict(X), atol=1e-6)


def test_decision_tree_validation() -> None:
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError):
        DecisionTreeClassifier(max_depth=0).fit(X, y)
    with pytest.raises(ValueError):
        DecisionTreeRegressor(min_samples_split=1).fit(X, y)
    with pytest.raises(ValueError):
        DecisionTreeClassifier().predict(X)
