"""CART Decision Trees for classification and regression with NumPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from minilearn.metrics import accuracy_score, r2_score
from minilearn.utils import ArrayLike, FloatArray, validate_X, validate_y


@dataclass
class _TreeNode:
    """Internal binary decision tree node."""

    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None
    value: FloatArray | float | None = None
    is_leaf: bool = False


class _BaseDecisionTree:
    """Shared validation and traversal logic for CART decision trees."""

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

    def _validate_base_parameters(self) -> None:
        if self.max_depth is not None:
            if (
                isinstance(self.max_depth, bool)
                or not isinstance(self.max_depth, int)
                or self.max_depth < 1
            ):
                raise ValueError(
                    f"max_depth must be a positive integer or None, got {self.max_depth!r}."
                )
        if (
            isinstance(self.min_samples_split, bool)
            or not isinstance(self.min_samples_split, int)
            or self.min_samples_split < 2
        ):
            raise ValueError(
                f"min_samples_split must be an integer >= 2, got {self.min_samples_split!r}."
            )
        if (
            isinstance(self.min_samples_leaf, bool)
            or not isinstance(self.min_samples_leaf, int)
            or self.min_samples_leaf < 1
        ):
            raise ValueError(
                f"min_samples_leaf must be an integer >= 1, got {self.min_samples_leaf!r}."
            )

    def _traverse(self, x: FloatArray, node: _TreeNode) -> FloatArray | float:
        while not node.is_leaf:
            assert node.feature_index is not None and node.threshold is not None
            if x[node.feature_index] <= node.threshold:
                assert node.left is not None
                node = node.left
            else:
                assert node.right is not None
                node = node.right
        assert node.value is not None
        return node.value

    def _tree_stats(self, node: _TreeNode, depth: int = 0) -> tuple[int, int]:
        if node.is_leaf:
            return depth, 1
        assert node.left is not None and node.right is not None
        ld, ll = self._tree_stats(node.left, depth + 1)
        rd, rl = self._tree_stats(node.right, depth + 1)
        return max(ld, rd), ll + rl


class DecisionTreeClassifier(_BaseDecisionTree):
    """A decision tree classifier using CART.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Impurity measure used to evaluate splits.
    max_depth : int or None, default=None
        Maximum depth of the tree. None means unlimited until leaves are pure.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    min_samples_leaf : int, default=1
        Minimum number of samples required to be at a leaf node.
    random_state : int or None, default=None
        Seed used when breaking ties among equally good features.
    """

    def __init__(
        self,
        *,
        criterion: Literal["gini", "entropy"] = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.criterion = criterion

    def _validate_parameters(self) -> None:
        self._validate_base_parameters()
        if self.criterion not in ("gini", "entropy"):
            raise ValueError(f"criterion must be 'gini' or 'entropy', got {self.criterion!r}.")

    def _impurity(self, counts: np.ndarray, total: int) -> float:
        if total == 0:
            return 0.0
        probs = counts / total
        if self.criterion == "gini":
            return float(1.0 - np.sum(probs * probs))
        nonzero = probs[probs > 0]
        return float(-np.sum(nonzero * np.log2(nonzero)))

    def _best_split(
        self,
        X: FloatArray,
        y_idx: np.ndarray,
        n_classes: int,
        rng: np.random.Generator,
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        parent_counts = np.bincount(y_idx, minlength=n_classes)
        parent_imp = self._impurity(parent_counts, n_samples)
        if parent_imp == 0.0:
            return None, None, 0.0

        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        feature_order = rng.permutation(n_features)
        for feat in feature_order:
            col = X[:, feat]
            order = np.argsort(col, kind="mergesort")
            sorted_col = col[order]
            sorted_y = y_idx[order]

            left_counts = np.zeros(n_classes, dtype=np.int64)
            right_counts = parent_counts.copy()

            for i in range(1, n_samples):
                c = sorted_y[i - 1]
                left_counts[c] += 1
                right_counts[c] -= 1

                if sorted_col[i] == sorted_col[i - 1]:
                    continue
                if i < self.min_samples_leaf or (n_samples - i) < self.min_samples_leaf:
                    continue

                left_imp = self._impurity(left_counts, i)
                right_imp = self._impurity(right_counts, n_samples - i)
                weighted_imp = (i * left_imp + (n_samples - i) * right_imp) / n_samples
                gain = parent_imp - weighted_imp

                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = int(feat)
                    best_thresh = 0.5 * float(sorted_col[i - 1] + sorted_col[i])

        return best_feat, best_thresh, best_gain

    def _build_tree(
        self,
        X: FloatArray,
        y_idx: np.ndarray,
        n_classes: int,
        depth: int,
        rng: np.random.Generator,
    ) -> _TreeNode:
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        probs = counts / np.sum(counts)

        if (
            len(y_idx) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or np.count_nonzero(counts) <= 1
        ):
            return _TreeNode(value=probs, is_leaf=True)

        feat, thresh, gain = self._best_split(X, y_idx, n_classes, rng)
        if feat is None or thresh is None or gain <= 0.0:
            return _TreeNode(value=probs, is_leaf=True)

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask
        left_node = self._build_tree(X[left_mask], y_idx[left_mask], n_classes, depth + 1, rng)
        right_node = self._build_tree(X[right_mask], y_idx[right_mask], n_classes, depth + 1, rng)
        return _TreeNode(
            feature_index=feat,
            threshold=thresh,
            left=left_node,
            right=right_node,
            is_leaf=False,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeClassifier:
        """Build a decision tree classifier from the training set (X, y)."""
        self._validate_parameters()
        features = validate_X(X).astype(np.float64, copy=False)
        targets = np.asarray(y)
        if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
            raise ValueError(
                f"y must be 1D with length {features.shape[0]}, got shape {targets.shape}."
            )

        classes, y_idx = np.unique(targets, return_inverse=True)
        rng = np.random.default_rng(self.random_state)

        self.classes_ = classes
        self.n_classes_ = len(classes)
        self.n_features_in_ = features.shape[1]
        self.tree_ = self._build_tree(features, y_idx, self.n_classes_, 0, rng)
        self.max_depth_, self.n_leaves_ = self._tree_stats(self.tree_)
        return self

    def predict_proba(self, X: ArrayLike) -> FloatArray:
        """Predict class probabilities of the input samples X."""
        if not hasattr(self, "tree_"):
            raise ValueError("This DecisionTreeClassifier instance is not fitted yet.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, expected {self.n_features_in_}."
            )
        probs = np.vstack([np.asarray(self._traverse(row, self.tree_)) for row in features])
        return probs

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict class for each sample in X."""
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the mean accuracy on the given test data and labels."""
        return accuracy_score(y, self.predict(X))


class DecisionTreeRegressor(_BaseDecisionTree):
    """A decision tree regressor using CART (minimizing squared error).

    Parameters
    ----------
    criterion : {"squared_error"}, default="squared_error"
        Function to measure the quality of a split.
    max_depth : int or None, default=None
        Maximum depth of the tree.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    min_samples_leaf : int, default=1
        Minimum number of samples required to be at a leaf node.
    random_state : int or None, default=None
        Seed used when breaking ties among equally good features.
    """

    def __init__(
        self,
        *,
        criterion: Literal["squared_error"] = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int | None = None,
    ) -> None:
        super().__init__(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.criterion = criterion

    def _validate_parameters(self) -> None:
        self._validate_base_parameters()
        if self.criterion != "squared_error":
            raise ValueError(f"criterion must be 'squared_error', got {self.criterion!r}.")

    def _best_split(
        self,
        X: FloatArray,
        y: FloatArray,
        rng: np.random.Generator,
    ) -> tuple[int | None, float | None, float]:
        n_samples, n_features = X.shape
        total_sum = float(np.sum(y))
        total_sq_sum = float(np.sum(y * y))
        parent_sse = total_sq_sum - (total_sum * total_sum) / n_samples
        if parent_sse <= 1e-12:
            return None, None, 0.0

        best_reduction = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None

        for feat in rng.permutation(n_features):
            col = X[:, feat]
            order = np.argsort(col, kind="mergesort")
            sorted_col = col[order]
            sorted_y = y[order]

            left_sum = 0.0
            left_sq = 0.0

            for i in range(1, n_samples):
                val = float(sorted_y[i - 1])
                left_sum += val
                left_sq += val * val

                if sorted_col[i] == sorted_col[i - 1]:
                    continue
                if i < self.min_samples_leaf or (n_samples - i) < self.min_samples_leaf:
                    continue

                right_sum = total_sum - left_sum
                right_sq = total_sq_sum - left_sq
                left_sse = left_sq - (left_sum * left_sum) / i
                right_sse = right_sq - (right_sum * right_sum) / (n_samples - i)
                reduction = parent_sse - (left_sse + right_sse)

                if reduction > best_reduction + 1e-12:
                    best_reduction = reduction
                    best_feat = int(feat)
                    best_thresh = 0.5 * float(sorted_col[i - 1] + sorted_col[i])

        return best_feat, best_thresh, best_reduction

    def _build_tree(
        self,
        X: FloatArray,
        y: FloatArray,
        depth: int,
        rng: np.random.Generator,
    ) -> _TreeNode:
        mean_val = float(np.mean(y))
        if (
            len(y) < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
            or np.allclose(y, y[0])
        ):
            return _TreeNode(value=mean_val, is_leaf=True)

        feat, thresh, reduction = self._best_split(X, y, rng)
        if feat is None or thresh is None or reduction <= 0.0:
            return _TreeNode(value=mean_val, is_leaf=True)

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask
        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1, rng)
        right_node = self._build_tree(X[right_mask], y[right_mask], depth + 1, rng)
        return _TreeNode(
            feature_index=feat,
            threshold=thresh,
            left=left_node,
            right=right_node,
            is_leaf=False,
        )

    def fit(self, X: ArrayLike, y: ArrayLike) -> DecisionTreeRegressor:
        """Build a decision tree regressor from the training set (X, y)."""
        self._validate_parameters()
        features = validate_X(X).astype(np.float64, copy=False)
        targets = validate_y(y, n_samples=features.shape[0]).astype(np.float64, copy=False)
        rng = np.random.default_rng(self.random_state)

        self.n_features_in_ = features.shape[1]
        self.tree_ = self._build_tree(features, targets, 0, rng)
        self.max_depth_, self.n_leaves_ = self._tree_stats(self.tree_)
        return self

    def predict(self, X: ArrayLike) -> FloatArray:
        """Predict regression target for X."""
        if not hasattr(self, "tree_"):
            raise ValueError("This DecisionTreeRegressor instance is not fitted yet.")
        features = validate_X(X).astype(np.float64, copy=False)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features, expected {self.n_features_in_}."
            )
        return np.array(
            [float(self._traverse(row, self.tree_)) for row in features],
            dtype=np.float64,
        )

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the coefficient of determination R^2 of the prediction."""
        return r2_score(y, self.predict(X))
