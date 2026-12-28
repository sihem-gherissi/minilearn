"""Multi-layer Perceptron (MLP) neural networks implemented with NumPy."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np

from minilearn.metrics import accuracy_score, r2_score
from minilearn.utils import ArrayLike, FloatArray, validate_X, validate_y


def _activate(z: FloatArray, activation: str) -> FloatArray:
    if activation == "relu":
        return np.maximum(0.0, z)
    if activation == "tanh":
        return np.tanh(z)
    if activation == "logistic":
        clipped = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    raise ValueError(f"Unsupported activation: {activation!r}.")


def _activate_grad(a: FloatArray, activation: str) -> FloatArray:
    if activation == "relu":
        return (a > 0.0).astype(np.float64)
    if activation == "tanh":
        return 1.0 - a * a
    if activation == "logistic":
        return a * (1.0 - a)
    raise ValueError(f"Unsupported activation: {activation!r}.")


def _softmax(z: FloatArray) -> FloatArray:
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


class _BaseMLP:
    """Shared training loop (Adam / SGD with L2 regularization) for MLP models."""

    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (100,),
        activation: Literal["relu", "tanh", "logistic"] = "relu",
        solver: Literal["adam", "sgd"] = "adam",
        alpha: float = 1e-4,
        batch_size: int | None = None,
        learning_rate_init: float = 1e-3,
        max_iter: int = 200,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _validate_parameters(self) -> None:
        if (
            not isinstance(self.hidden_layer_sizes, tuple)
            or len(self.hidden_layer_sizes) == 0
            or any(
                isinstance(h, bool) or not isinstance(h, int) or h < 1
                for h in self.hidden_layer_sizes
            )
        ):
            raise ValueError(
                "hidden_layer_sizes must be a non-empty tuple of positive ints, "
                f"got {self.hidden_layer_sizes!r}."
            )
        if self.activation not in ("relu", "tanh", "logistic"):
            raise ValueError(
                f"activation must be 'relu', 'tanh', or 'logistic', got {self.activation!r}."
            )
        if self.solver not in ("adam", "sgd"):
            raise ValueError(f"solver must be 'adam' or 'sgd', got {self.solver!r}.")
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha!r}.")
        if self.learning_rate_init <= 0.0:
            raise ValueError(
                f"learning_rate_init must be positive, got {self.learning_rate_init!r}."
            )
        if (
            isinstance(self.max_iter, bool)
            or not isinstance(self.max_iter, int)
            or self.max_iter < 1
        ):
            raise ValueError(f"max_iter must be a positive integer, got {self.max_iter!r}.")
        if self.tol < 0.0:
            raise ValueError(f"tol must be non-negative, got {self.tol!r}.")
        if self.batch_size is not None:
            if (
                isinstance(self.batch_size, bool)
                or not isinstance(self.batch_size, int)
                or self.batch_size < 1
            ):
                raise ValueError(
                    "batch_size must be a positive integer or None, "
                    f"got {self.batch_size!r}."
                )

    def _init_weights(
        self,
        layer_sizes: list[int],
        rng: np.random.Generator,
    ) -> tuple[list[FloatArray], list[FloatArray]]:
        coefs: list[FloatArray] = []
        intercepts: list[FloatArray] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:], strict=True):
            if self.activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            coefs.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            intercepts.append(np.zeros(fan_out, dtype=np.float64))
        return coefs, intercepts

    def _forward(self, X: FloatArray) -> list[FloatArray]:
        activations: list[FloatArray] = [X]
        a = X
        for idx, (w, b) in enumerate(zip(self.coefs_, self.intercepts_, strict=True)):
            z = a @ w + b
            if idx < len(self.coefs_) - 1:
                a = _activate(z, self.activation)
            else:
                a = z  # raw linear output; subclass applies softmax or identity
            activations.append(a)
        return activations

    def _fit_network(
        self,
        X: FloatArray,
        Y_target: FloatArray,
        n_outputs: int,
        is_classifier: bool,
    ) -> None:
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        layer_sizes = [n_features, *self.hidden_layer_sizes, n_outputs]
        self.coefs_, self.intercepts_ = self._init_weights(layer_sizes, rng)

        batch_size = min(
            n_samples,
            self.batch_size if self.batch_size is not None else min(200, n_samples),
        )

        # Adam state
        m_w = [np.zeros_like(w) for w in self.coefs_]
        v_w = [np.zeros_like(w) for w in self.coefs_]
        m_b = [np.zeros_like(b) for b in self.intercepts_]
        v_b = [np.zeros_like(b) for b in self.intercepts_]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        loss_curve: list[float] = []
        converged = False
        no_improve = 0
        best_loss = np.inf

        for _epoch in range(1, self.max_iter + 1):
            perm = rng.permutation(n_samples)
            epoch_loss = 0.0
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                Xb = X[idx]
                Yb = Y_target[idx]
                m = Xb.shape[0]

                activations = self._forward(Xb)
                logits = activations[-1]

                if is_classifier:
                    probs = _softmax(logits)
                    loss = -float(np.sum(Yb * np.log(np.clip(probs, 1e-15, 1.0)))) / m
                    delta = (probs - Yb) / m
                else:
                    diff = logits - Yb
                    loss = 0.5 * float(np.mean(np.sum(diff * diff, axis=1)))
                    delta = diff / m

                l2_term = 0.5 * self.alpha * sum(float(np.sum(w * w)) for w in self.coefs_) / m
                epoch_loss += (loss + l2_term) * m

                # Backpropagation
                grad_w = [np.empty_like(w) for w in self.coefs_]
                grad_b = [np.empty_like(b) for b in self.intercepts_]

                for layer in range(len(self.coefs_) - 1, -1, -1):
                    grad_w[layer] = (
                        activations[layer].T @ delta + (self.alpha / m) * self.coefs_[layer]
                    )
                    grad_b[layer] = np.sum(delta, axis=0)
                    if layer > 0:
                        delta = (delta @ self.coefs_[layer].T) * _activate_grad(
                            activations[layer], self.activation
                        )

                step += 1
                if self.solver == "adam":
                    for i in range(len(self.coefs_)):
                        m_w[i] = beta1 * m_w[i] + (1.0 - beta1) * grad_w[i]
                        v_w[i] = beta2 * v_w[i] + (1.0 - beta2) * (grad_w[i] ** 2)
                        m_b[i] = beta1 * m_b[i] + (1.0 - beta1) * grad_b[i]
                        v_b[i] = beta2 * v_b[i] + (1.0 - beta2) * (grad_b[i] ** 2)

                        mw_hat = m_w[i] / (1.0 - beta1 ** step)
                        vw_hat = v_w[i] / (1.0 - beta2 ** step)
                        mb_hat = m_b[i] / (1.0 - beta1 ** step)
                        vb_hat = v_b[i] / (1.0 - beta2 ** step)

                        self.coefs_[i] -= self.learning_rate_init * mw_hat / (np.sqrt(vw_hat) + eps)
                        self.intercepts_[i] -= (
                            self.learning_rate_init * mb_hat / (np.sqrt(vb_hat) + eps)
                        )
                else:
                    for i in range(len(self.coefs_)):
                        self.coefs_[i] -= self.learning_rate_init * grad_w[i]
                        self.intercepts_[i] -= self.learning_rate_init * grad_b[i]

            avg_loss = epoch_loss / n_samples
            loss_curve.append(avg_loss)

            if avg_loss < best_loss - self.tol:
                best_loss = avg_loss
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= 10:
                    converged = True
                    break

        if not converged:
            warnings.warn(
                f"Stochastic Optimizer: Maximum iterations ({self.max_iter}) reached "
                "and optimization has not converged.",
                RuntimeWarning,
                stacklevel=3,
            )

        self.n_iter_ = len(loss_curve)
        self.loss_curve_ = loss_curve
        self.n_features_in_ = n_features


class MLPClassifier(_BaseMLP):
    """Multi-layer Perceptron classifier trained with backpropagation."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> MLPClassifier:
        """Fit the model to data matrix X and target(s) y."""
        self._validate_parameters()
        features = validate_X(X).astype(np.float64, copy=False)
        targets = np.asarray(y)
        if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
            raise ValueError(
                f"y must be 1D with length {features.shape[0]}, got shape {targets.shape}."
            )

        classes, y_idx = np.unique(targets, return_inverse=True)
        n_classes = len(classes)
        Y_onehot = np.eye(n_classes, dtype=np.float64)[y_idx]

        self.classes_ = classes
        self.n_outputs_ = n_classes
        self._fit_network(features, Y_onehot, n_classes, is_classifier=True)
        return self

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Probability estimates."""
        if not hasattr(self, "coefs_"):
            raise ValueError("This MLPClassifier instance is not fitted yet.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, expected {self.n_features_in_}."
            )
        logits = self._forward(features)[-1]
        return _softmax(logits)

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict using the multi-layer perceptron classifier."""
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the mean accuracy on the given test data and labels."""
        return accuracy_score(y, self.predict(X))


class MLPRegressor(_BaseMLP):
    """Multi-layer Perceptron regressor trained with backpropagation."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> MLPRegressor:
        """Fit the model to data matrix X and target y."""
        self._validate_parameters()
        features = validate_X(X).astype(np.float64, copy=False)
        targets = validate_y(y, n_samples=features.shape[0]).astype(np.float64, copy=False)
        Y_col = targets[:, np.newaxis]
        self.n_outputs_ = 1
        self._fit_network(features, Y_col, 1, is_classifier=False)
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict using the multi-layer perceptron model."""
        if not hasattr(self, "coefs_"):
            raise ValueError("This MLPRegressor instance is not fitted yet.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, expected {self.n_features_in_}."
            )
        return self._forward(features)[-1].ravel()

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the coefficient of determination R^2 of the prediction."""
        return r2_score(y, self.predict(X))
