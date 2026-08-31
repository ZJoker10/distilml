"""From-scratch logistic regression trained with gradient descent.

The model outputs probabilities via the sigmoid function:

    p = σ(X·w) = 1 / (1 + exp(-X·w))

and is optimised by minimising the binary cross-entropy loss with L2
regularisation using batch gradient descent. For multi-class problems a
one-vs-rest ensemble of binary classifiers is trained.
"""

import numpy as np


def sigmoid(z):
    # Numerically stable sigmoid.
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class _BinaryLogistic:
    """Internal binary logistic regression (one class vs the rest)."""

    def __init__(self, lr, epochs, l2, tol):
        self.lr, self.epochs, self.l2, self.tol = lr, epochs, l2, tol
        self.weights = None
        self.intercept_ = 0.0
        self.loss_history = []

    def fit(self, X, yb, mu, std):
        Xb = np.hstack([np.ones((len(yb), 1)), (X - mu) / std])
        n, d = Xb.shape
        w = np.zeros(d)
        prev_loss = float("inf")
        for it in range(self.epochs):
            p = sigmoid(Xb @ w)
            grad = Xb.T @ (p - yb)
            grad += self.l2 * np.r_[0.0, w[1:]]
            w -= self.lr * grad
            loss = -np.mean(yb * np.log(p + 1e-12) +
                            (1 - yb) * np.log(1 - p + 1e-12))
            loss += 0.5 * self.l2 * np.sum(w[1:] ** 2)
            self.loss_history.append(loss)
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        self.intercept_ = float(w[0] - (w[1:] / std) @ mu)
        self.weights = w[1:] / std
        return self

    def decision_function(self, X):
        return self.intercept_ + X @ self.weights

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))


class LogisticRegression:
    """Logistic regression (binary or multi-class via one-vs-rest).

    Implemented purely in NumPy.
    """

    def __init__(self, lr: float = 0.05, epochs: int = 2000, l2: float = 1e-4,
                 tol: float = 1e-6):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.tol = tol
        self.classes_ = None
        self._models = []
        self._mu = None
        self._std = None
        self._feature_names = None
        self.loss_history = []

    def fit(self, X, y, feature_names=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.classes_ = np.unique(y)
        self._feature_names = feature_names or [
            f"feature_{i}" for i in range(X.shape[1])
        ]
        self._mu = X.mean(axis=0)
        self._std = X.std(axis=0) + 1e-8
        self._models = []
        for c in self.classes_:
            yb = (y == c).astype(float)
            m = _BinaryLogistic(self.lr, self.epochs, self.l2, self.tol)
            m.fit(X, yb, self._mu, self._std)
            self._models.append(m)
        # Aggregate loss history from the first binary model.
        self.loss_history = self._models[0].loss_history
        self.weights = self._models[0].weights
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if len(self._models) == 1:
            return self._models[0].predict_proba(X)
        scores = np.column_stack([m.decision_function(X) for m in self._models])
        return sigmoid(scores)

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        probs = self.predict_proba(X)
        if len(self._models) == 1:
            return ((probs >= 0.5).astype(int) *
                    (self.classes_[1] - self.classes_[0]) + self.classes_[0])
        return self.classes_[probs.argmax(axis=1)]

    def score(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        return np.mean(self.predict(X) == y)
