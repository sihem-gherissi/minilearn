"""Tests for PCA dimensionality reduction."""

import numpy as np
import pytest
from sklearn.decomposition import PCA as SklearnPCA

from minilearn.decomposition import PCA


@pytest.fixture
def correlated_data() -> np.ndarray:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(80, 4))
    X[:, 2] = 2.5 * X[:, 0] + 0.1 * rng.normal(size=80)
    X[:, 3] = -1.5 * X[:, 1] + 0.1 * rng.normal(size=80)
    return X


@pytest.mark.parametrize("n_components", [2, 3, None])
def test_pca_matches_sklearn(correlated_data: np.ndarray, n_components: int | None) -> None:
    pca = PCA(n_components=n_components)
    assert pca.fit(correlated_data) is pca

    sk = SklearnPCA(n_components=n_components).fit(correlated_data)
    np.testing.assert_allclose(pca.explained_variance_, sk.explained_variance_, rtol=1e-6)
    np.testing.assert_allclose(
        pca.explained_variance_ratio_, sk.explained_variance_ratio_, rtol=1e-6)
    np.testing.assert_allclose(np.abs(pca.components_), np.abs(sk.components_), atol=1e-6)
    np.testing.assert_allclose(
        np.abs(pca.transform(correlated_data)),
        np.abs(sk.transform(correlated_data)),
        atol=1e-6,
    )


def test_pca_variance_ratio_and_inverse_transform(correlated_data: np.ndarray) -> None:
    pca = PCA(n_components=0.95).fit(correlated_data)
    assert np.sum(pca.explained_variance_ratio_) >= 0.95

    full_pca = PCA().fit(correlated_data)
    Z = full_pca.transform(correlated_data)
    reconstructed = full_pca.inverse_transform(Z)
    np.testing.assert_allclose(reconstructed, correlated_data, atol=1e-10)


def test_pca_validation_errors(correlated_data: np.ndarray) -> None:
    with pytest.raises(ValueError):
        PCA(n_components=5).fit(correlated_data)
    with pytest.raises(ValueError):
        PCA(n_components=1.5).fit(correlated_data)
    with pytest.raises(ValueError):
        PCA(n_components=2).transform(correlated_data)
