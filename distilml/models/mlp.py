"""From-scratch multi-layer perceptron classifier.

A fully-connected feedforward neural network with one hidden layer, trained
with backpropagation and batch gradient descent. Intentionally minimal and
readable so the forward/backward pass maths is easy to follow.

Forward pass (single hidden layer):
    z1 = X·W1 + b1
    a1 = ReLU(z1)
    z2 = a1·W2 + b2
    p  = softmax(z2)

The cross-entropy loss is backpropagated to compute gradients w.r.t. every
weight, then gradient descent updates the parameters.
"""

import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def relu(x):
    return np.maximum(0.0, x)


class MLP:
    """Two-layer neural network classifier (binary or multi-class).

    Implemented purely in NumPy — no autograd, no framework.
    """

    def __init__(self, hidden_size: int = 16, lr: float = 0.2,
                 epochs: int = 1500, l2: float = 1e-4, seed: int = 42):
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.W1 = None
        self.b1 = None
        self.W2 = None
        self.b2 = None
        self.loss_history = []
        self.classes_ = None

    def _init_weights(self, n_in, n_out):
        rng = np.random.default_rng(self.seed)
        # He initialisation for ReLU layers.
        return rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in)

    def fit(self, X, y, feature_names=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel().astype(int)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        n_classes = len(self.classes_)
        y_onehot = np.zeros((len(y), n_classes))
        y_onehot[np.arange(len(y)), y] = 1.0

        # Standardise inputs.
        mu = X.mean(axis=0)
        std = X.std(axis=0) + 1e-8
        Xs = (X - mu) / std

        self.W1 = self._init_weights(n_features, self.hidden_size)
        self.b1 = np.zeros(self.hidden_size)
        self.W2 = self._init_weights(self.hidden_size, n_classes)
        self.b2 = np.zeros(n_classes)

        n = len(y)
        prev_loss = float("inf")
        for _ in range(self.epochs):
            # Forward.
            z1 = Xs @ self.W1 + self.b1
            a1 = relu(z1)
            z2 = a1 @ self.W2 + self.b2
            p = softmax(z2)

            # Loss + gradient of cross-entropy w.r.t. logits.
            dL_dz2 = (p - y_onehot) / n
            grad_W2 = a1.T @ dL_dz2 + self.l2 * self.W2
            grad_b2 = dL_dz2.sum(axis=0)

            dL_da1 = dL_dz2 @ self.W2.T
            dL_dz1 = dL_da1 * (a1 > 0)  # ReLU derivative
            grad_W1 = Xs.T @ dL_dz1 + self.l2 * self.W1
            grad_b1 = dL_dz1.sum(axis=0)

            self.W2 -= self.lr * grad_W2
            self.b2 -= self.lr * grad_b2
            self.W1 -= self.lr * grad_W1
            self.b1 -= self.lr * grad_b1

            eps = 1e-12
            loss = -np.mean(np.sum(y_onehot * np.log(p + eps), axis=1))
            loss += 0.5 * self.l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
            self.loss_history.append(loss)

            if abs(prev_loss - loss) < 1e-8:
                break
            prev_loss = loss

        self._mu, self._std = mu, std
        return self

    def _predict_proba_raw(self, X):
        Xs = (X - self._mu) / self._std
        a1 = relu(Xs @ self.W1 + self.b1)
        z2 = a1 @ self.W2 + self.b2
        return softmax(z2)

    def predict_proba(self, X):
        return self._predict_proba_raw(np.asarray(X, dtype=float))

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        probs = self._predict_proba_raw(X)
        return self.classes_[probs.argmax(axis=1)]

    def score(self, X, y):
        y = np.asarray(y, dtype=float).ravel().astype(int)
        return np.mean(self.predict(X) == y)
