"""Tests for MLPClassifier and MLPRegressor."""

import numpy as np
import pytest

from minilearn.neural_network import MLPClassifier, MLPRegressor


@pytest.mark.parametrize("activation", ["relu", "tanh", "logistic"])
def test_mlp_classifier_learns_xor(activation: str) -> None:
    rng = np.random.default_rng(42)
    X = rng.uniform(-1.0, 1.0, size=(160, 2))
    y = ((X[:, 0] > 0.0) ^ (X[:, 1] > 0.0)).astype(int)

    clf = MLPClassifier(
        hidden_layer_sizes=(16, 16),
        activation=activation,
        learning_rate_init=0.02,
        max_iter=300,
        random_state=42,
    )
    assert clf.fit(X, y) is clf
    assert clf.score(X, y) >= 0.85
    probs = clf.predict_proba(X)
    assert probs.shape == (160, 2)
    np.testing.assert_allclose(np.sum(probs, axis=1), 1.0, atol=1e-6)


def test_mlp_regressor_learns_nonlinear_function() -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(-2.0, 2.0, size=(150, 1))
    y = X[:, 0] ** 2

    reg = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        learning_rate_init=0.01,
        max_iter=300,
        random_state=7,
    )
    assert reg.fit(X, y) is reg
    assert reg.score(X, y) >= 0.90
    assert reg.loss_curve_[-1] < reg.loss_curve_[0]


def test_mlp_validation_errors() -> None:
    X = np.array([[0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError):
        MLPClassifier(hidden_layer_sizes=()).fit(X, y)
    with pytest.raises(ValueError):
        MLPRegressor(alpha=-1.0).fit(X, y)
    with pytest.raises(ValueError):
        MLPClassifier().predict(X)
