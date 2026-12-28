"""K-Means clustering implemented with NumPy."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np

from minilearn.utils import ArrayLike, FloatArray, validate_X


class KMeans:
    """K-Means clustering.

    Parameters
    ----------
    n_clusters : int, default=8
        Number of clusters to form and centroids to generate.
    init : {"k-means++", "random"}, default="k-means++"
        Method for centroid initialization.
    max_iter : int, default=300
        Maximum number of iterations of the k-means algorithm.
    tol : float, default=1e-4
        Relative tolerance with regards to Frobenius norm of the difference
        in the cluster centers of two consecutive iterations to declare convergence.
    random_state : int or None, default=None
        Seed for reproducible centroid initialization.

    Attributes
    ----------
    cluster_centers_ : FloatArray of shape (n_clusters, n_features)
        Coordinates of cluster centers.
    labels_ : np.ndarray of shape (n_samples,)
        Index of the cluster each sample belongs to.
    inertia_ : float
        Sum of squared distances of samples to their closest cluster center.
    n_iter_ : int
        Number of iterations run.
    n_features_in_ : int
        Number of features seen during ``fit``.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        init: Literal["k-means++", "random"] = "k-means++",
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _validate_parameters(self, n_samples: int) -> None:
        if isinstance(self.n_clusters, bool) or not isinstance(self.n_clusters, int) or\
                 self.n_clusters < 1:
            raise ValueError(f"n_clusters must be a positive integer, got {self.n_clusters!r}.")
        if self.n_clusters > n_samples:
            raise ValueError(
                f"n_clusters={self.n_clusters} cannot exceed n_samples={n_samples}."
            )
        if self.init not in ("k-means++", "random"):
            raise ValueError(f"init must be 'k-means++' or 'random', got {self.init!r}.")
        if isinstance(self.max_iter, bool) or not isinstance(self.max_iter, int) or\
                 self.max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {self.max_iter!r}.")
        if self.tol < 0:
            raise ValueError(f"tol must be non-negative, got {self.tol!r}.")

    def _init_centroids(self, X: FloatArray, rng: np.random.Generator) -> FloatArray:
        n_samples = X.shape[0]
        if self.init == "random":
            indices = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[indices].copy()

        # k-means++ initialization
        centers = np.empty((self.n_clusters, X.shape[1]), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = X[first_idx]
        closest_dist_sq = np.sum((X - centers[0]) ** 2, axis=1)

        for c in range(1, self.n_clusters):
            total = float(np.sum(closest_dist_sq))
            if total <= 0.0:
                idx = int(rng.integers(0, n_samples))
            else:
                probs = closest_dist_sq / total
                idx = int(rng.choice(n_samples, p=probs))
            centers[c] = X[idx]
            dist_sq = np.sum((X - centers[c]) ** 2, axis=1)
            closest_dist_sq = np.minimum(closest_dist_sq, dist_sq)

        return centers

    @staticmethod
    def _pairwise_sq_distances(X: FloatArray, centers: FloatArray) -> FloatArray:
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 x.c
        x_sq = np.sum(X * X, axis=1, keepdims=True)
        c_sq = np.sum(centers * centers, axis=1, keepdims=True).T
        dist_sq = x_sq + c_sq - 2.0 * (X @ centers.T)
        return np.maximum(dist_sq, 0.0)

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> KMeans:
        """Compute k-means clustering.

        Parameters
        ----------
        X : ArrayLike of shape (n_samples, n_features)
            Training instances to cluster.
        y : Ignored
            Not used, present for API consistency.

        Returns
        -------
        self : KMeans
            Fitted estimator.
        """
        features = validate_X(X).astype(np.float64, copy=False)
        n_samples, n_features = features.shape
        self._validate_parameters(n_samples)

        rng = np.random.default_rng(self.random_state)
        centers = self._init_centroids(features, rng)

        labels = np.zeros(n_samples, dtype=np.int64)
        inertia = 0.0
        converged = False
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration
            dist_sq = self._pairwise_sq_distances(features, centers)
            labels = np.argmin(dist_sq, axis=1)
            inertia = float(np.sum(dist_sq[np.arange(n_samples), labels]))

            new_centers = np.empty_like(centers)
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centers[k] = np.mean(features[mask], axis=0)
                else:
                    # Reassign empty cluster to farthest point from current centers
                    farthest_idx = int(np.argmax(dist_sq[np.arange(n_samples), labels]))
                    new_centers[k] = features[farthest_idx]

            shift = float(np.linalg.norm(new_centers - centers))
            centers = new_centers
            if shift <= self.tol:
                converged = True
                break

        if not converged:
            warnings.warn(
                f"KMeans did not converge within max_iter={self.max_iter}.",
                RuntimeWarning,
                stacklevel=2,
            )

        dist_sq = self._pairwise_sq_distances(features, centers)
        labels = np.argmin(dist_sq, axis=1)
        inertia = float(np.sum(dist_sq[np.arange(n_samples), labels]))

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = inertia
        self.n_iter_ = n_iter
        self.n_features_in_ = n_features
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the closest cluster each sample in X belongs to."""
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("This KMeans instance is not fitted yet. Call 'fit' first.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, "
                f"but KMeans is expecting {self.n_features_in_} features."
            )
        dist_sq = self._pairwise_sq_distances(features, self.cluster_centers_)
        return np.argmin(dist_sq, axis=1)

    def transform(self, X: ArrayLike) -> FloatArray:
        """Transform X to a cluster-distance space."""
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("This KMeans instance is not fitted yet. Call 'fit' first.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, "
                f"but KMeans is expecting {self.n_features_in_} features."
            )
        return np.sqrt(self._pairwise_sq_distances(features, self.cluster_centers_))

    def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Compute cluster centers and predict cluster index for each sample."""
        return self.fit(X, y).labels_

    def score(self, X: ArrayLike, y: ArrayLike | None = None) -> float:
        """Opposite of the value of X on the K-means objective (negative inertia)."""
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("This KMeans instance is not fitted yet. Call 'fit' first.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, "
                f"but KMeans is expecting {self.n_features_in_} features."
            )
        dist_sq = self._pairwise_sq_distances(features, self.cluster_centers_)
        labels = np.argmin(dist_sq, axis=1)
        return -float(np.sum(dist_sq[np.arange(features.shape[0]), labels]))
