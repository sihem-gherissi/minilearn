"""Principal Component Analysis (PCA) implemented with NumPy SVD."""

from __future__ import annotations

import numpy as np

from minilearn.utils import ArrayLike, FloatArray, validate_X


class PCA:
    """Principal component analysis (PCA).

    Linear dimensionality reduction using Singular Value Decomposition (SVD)
    of the data to project it to a lower dimensional space.

    Parameters
    ----------
    n_components : int, float, or None, default=None
        Number of components to keep.
        - If None, all components are kept (``min(n_samples, n_features)``).
        - If int, exact number of components.
        - If float in (0, 1), select the number of components such that the
          amount of variance explained is greater than the specified percentage.

    Attributes
    ----------
    components_ : FloatArray of shape (n_components_, n_features)
        Principal axes in feature space.
    explained_variance_ : FloatArray of shape (n_components_,)
        The amount of variance explained by each of the selected components.
    explained_variance_ratio_ : FloatArray of shape (n_components_,)
        Percentage of variance explained by each of the selected components.
    singular_values_ : FloatArray of shape (n_components_,)
        The singular values corresponding to each of the selected components.
    mean_ : FloatArray of shape (n_features,)
        Per-feature empirical mean, estimated from the training set.
    n_components_ : int
        The estimated number of components.
    n_features_in_ : int
        Number of features seen during ``fit``.
    n_samples_ : int
        Number of samples seen during ``fit``.
    """

    def __init__(self, *, n_components: int | float | None = None) -> None:
        self.n_components = n_components

    def _validate_parameters(self, n_samples: int, n_features: int) -> None:
        max_components = min(n_samples, n_features)
        if self.n_components is None:
            return
        if isinstance(self.n_components, bool):
            raise ValueError("n_components cannot be a boolean.")
        if isinstance(self.n_components, int):
            if self.n_components < 1 or self.n_components > max_components:
                raise ValueError(
                    f"n_components={self.n_components} must be between 1 and "
                    f"min(n_samples, n_features)={max_components}."
                )
        elif isinstance(self.n_components, float):
            if not (0.0 < self.n_components < 1.0):
                raise ValueError(
                    f"n_components as float must be in (0, 1), got {self.n_components!r}."
                )
        else:
            raise ValueError(f"Invalid n_components: {self.n_components!r}.")

    @staticmethod
    def _svd_flip(u: FloatArray, vt: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Ensure deterministic signs by making the largest abs value in each row of vt positive."""
        max_abs_cols = np.argmax(np.abs(vt), axis=1)
        signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_cols])
        signs[signs == 0] = 1.0
        u = u * signs
        vt = vt * signs[:, np.newaxis]
        return u, vt

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> PCA:
        """Fit the PCA model with X."""
        features = validate_X(X).astype(np.float64, copy=False)
        n_samples, n_features = features.shape
        self._validate_parameters(n_samples, n_features)

        mean = np.mean(features, axis=0)
        centered = features - mean

        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        u, vt = self._svd_flip(u, vt)

        if n_samples > 1:
            explained_variance = (s ** 2) / (n_samples - 1)
        else:
            explained_variance = np.zeros_like(s)
        total_var = float(np.sum(explained_variance))
        if total_var > 0.0:
            explained_variance_ratio = explained_variance / total_var
        else:
            explained_variance_ratio = np.zeros_like(explained_variance)

        if self.n_components is None:
            n_comp = min(n_samples, n_features)
        elif isinstance(self.n_components, float):
            cum_ratio = np.cumsum(explained_variance_ratio)
            n_comp = int(np.searchsorted(cum_ratio, self.n_components, side="left") + 1)
            n_comp = min(n_comp, len(s))
        else:
            n_comp = self.n_components

        self.mean_ = mean
        self.n_samples_ = n_samples
        self.n_features_in_ = n_features
        self.n_components_ = n_comp
        self.components_ = vt[:n_comp].copy()
        self.explained_variance_ = explained_variance[:n_comp].copy()
        self.explained_variance_ratio_ = explained_variance_ratio[:n_comp].copy()
        self.singular_values_ = s[:n_comp].copy()
        return self

    def transform(self, X: ArrayLike) -> FloatArray:
        """Apply dimensionality reduction to X."""
        if not hasattr(self, "components_"):
            raise ValueError("This PCA instance is not fitted yet. Call 'fit' first.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, but PCA is expecting "
                f"{self.n_features_in_} features."
            )
        return (features - self.mean_) @ self.components_.T

    def fit_transform(self, X: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
        """Fit the model with X and apply the dimensionality reduction on X."""
        return self.fit(X, y).transform(X)

    def inverse_transform(self, X: ArrayLike) -> FloatArray:
        """Transform data back to its original space."""
        if not hasattr(self, "components_"):
            raise ValueError("This PCA instance is not fitted yet. Call 'fit' first.")
        projected = validate_X(X).astype(np.float64, copy=False)
        if projected.shape[1] != self.n_components_:
            raise ValueError(
                f"X has {projected.shape[1]} components, but PCA is expecting {self.n_components_}."
            )
        return projected @ self.components_ + self.mean_
