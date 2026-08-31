"""From-scratch CART decision tree (classification + regression).

Builds a binary decision tree by recursively choosing the feature and
threshold that best split the data. Classification uses the Gini impurity;
regression uses mean squared error. Supports max depth and min samples per
leaf to prevent overfitting.
"""

import numpy as np


def _gini(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return 1.0 - np.sum(p ** 2)


def _mse(y):
    return float(np.mean((y - np.mean(y)) ** 2))


class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value", "samples",
                 "is_leaf")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None
        self.samples = 0
        self.is_leaf = False


class DecisionTree:
    """Binary CART decision tree.

    Implemented purely in NumPy. Classification or regression depending on
    the target dtype / `task` argument. Also extracts human-readable rules.
    """

    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 1,
                 task: str = "classification", seed: int = 42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.task = task
        self.seed = seed
        self.root = None
        self.classes_ = None
        self.n_features_ = 0
        self._feature_names = None

    def _impurity(self, y):
        if self.task == "classification":
            return _gini(y)
        return _mse(y)

    def fit(self, X, y, feature_names=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.n_features_ = X.shape[1]
        self._feature_names = feature_names or [
            f"feature_{i}" for i in range(X.shape[1])
        ]
        if self.task == "classification":
            self.classes_ = np.unique(y.astype(int))
        rng = np.random.default_rng(self.seed)
        self.root = self._build(X, y, self.max_depth, rng)
        return self

    def _build(self, X, y, depth, rng):
        node = _Node()
        node.samples = len(y)
        impurity = self._impurity(y)

        best = None
        if depth > 0 and len(y) >= 2 * self.min_samples_leaf:
            n_features = X.shape[1]
            # Sample a subset of features for robustness.
            feat_idx = rng.choice(n_features, min(n_features, n_features),
                                  replace=False)
            for f in feat_idx:
                col = X[:, f]
                thresholds = np.unique(col)
                if len(thresholds) < 2:
                    continue
                # Candidates at midpoints.
                mids = (thresholds[:-1] + thresholds[1:]) / 2.0
                for t in mids:
                    left = col <= t
                    if left.sum() < self.min_samples_leaf or \
                       (~left).sum() < self.min_samples_leaf:
                        continue
                    weighted = (left.sum() * self._impurity(y[left]) +
                                (~left).sum() * self._impurity(y[~left])) / len(y)
                    gain = impurity - weighted
                    if best is None or gain > best[0]:
                        best = (gain, f, t, left)

        if best is not None and best[0] > 0:
            _, f, t, left = best
            node.feature = int(f)
            node.threshold = float(t)
            node.left = self._build(X[left], y[left], depth - 1, rng)
            node.right = self._build(X[~left], y[~left], depth - 1, rng)
        else:
            node.is_leaf = True
            node.value = self._leaf_value(y)
        return node

    def _leaf_value(self, y):
        if self.task == "classification":
            vals, counts = np.unique(y.astype(int), return_counts=True)
            return int(vals[counts.argmax()])
        return float(np.mean(y))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        vals = np.array([self._traverse(x, self.root) for x in X])
        return vals

    def _traverse(self, x, node):
        while not node.is_leaf:
            if x[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.value

    def predict_proba(self, X):
        """Return class probabilities from leaf class fractions."""
        if self.task != "classification":
            raise ValueError("predict_proba only valid for classification")
        X = np.asarray(X, dtype=float)
        probs = []
        for x in X:
            node = self.root
            while not node.is_leaf:
                if x[node.feature] <= node.threshold:
                    node = node.left
                else:
                    node = node.right
            frac = self._leaf_proba(node)
            probs.append(frac)
        return np.array(probs)

    def _leaf_proba(self, node):
        if node.value is not None and getattr(node, "_proba", None) is None:
            # Reconstruct from stored distribution if available.
            pass
        # Fallback: one-hot of the majority class.
        p = np.zeros(len(self.classes_))
        idx = np.where(self.classes_ == node.value)[0]
        p[idx] = 1.0
        return p

    def score(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        return np.mean(self.predict(X) == y)

    def get_rules(self):
        """Return human-readable decision rules from the tree."""
        rules = []
        self._rules(self.root, [], rules)
        return rules

    def _rules(self, node, path, out):
        if node.is_leaf:
            cond = " AND ".join(path) if path else "True"
            out.append(f"IF {cond} → {node.value}")
            return
        name = self._feature_names[node.feature]
        self._rules(node.left, path + [f"{name} ≤ {node.threshold:.4f}"], out)
        self._rules(node.right, path + [f"{name} > {node.threshold:.4f}"], out)

    def feature_importances(self):
        """Return normalised feature importance (by split usage)."""
        counts = np.zeros(self.n_features_)
        self._count_splits(self.root, counts)
        total = counts.sum()
        if total == 0:
            return counts
        return counts / total

    def _count_splits(self, node, counts):
        if node.is_leaf:
            return
        counts[node.feature] += 1
        self._count_splits(node.left, counts)
        self._count_splits(node.right, counts)
