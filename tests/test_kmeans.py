"""Tests for KMeans clustering."""

import numpy as np
import pytest
from sklearn.cluster import KMeans as SklearnKMeans

from minilearn.cluster import KMeans


@pytest.fixture
def blob_data() -> np.ndarray:
    rng = np.random.default_rng(42)
    c1 = rng.normal(loc=[0.0, 0.0], scale=0.35, size=(40, 2))
    c2 = rng.normal(loc=[5.0, 5.0], scale=0.35, size=(40, 2))
    c3 = rng.normal(loc=[0.0, 6.0], scale=0.35, size=(40, 2))
    return np.vstack([c1, c2, c3])


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_kmeans_recovers_clusters(blob_data: np.ndarray, init: str) -> None:
    model = KMeans(n_clusters=3, init=init, random_state=42)
    assert model.fit(blob_data) is model

    sk = SklearnKMeans(n_clusters=3, n_init=10, random_state=42).fit(blob_data)
    np.testing.assert_allclose(model.inertia_, sk.inertia_, rtol=1e-2)
    assert model.score(blob_data) == pytest.approx(-model.inertia_)


def test_kmeans_predict_and_transform(blob_data: np.ndarray) -> None:
    model = KMeans(n_clusters=3, random_state=7).fit(blob_data)
    preds = model.predict(blob_data)
    assert np.array_equal(preds, model.labels_)

    dists = model.transform(blob_data)
    assert dists.shape == (blob_data.shape[0], 3)
    assert np.array_equal(np.argmin(dists, axis=1), preds)


def test_kmeans_validation_errors(blob_data: np.ndarray) -> None:
    with pytest.raises(ValueError):
        KMeans(n_clusters=0).fit(blob_data)
    with pytest.raises(ValueError):
        KMeans(n_clusters=len(blob_data) + 1).fit(blob_data)
    with pytest.raises(ValueError):
        KMeans().predict(blob_data)
