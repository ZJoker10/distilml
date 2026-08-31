"""From-scratch linear regression using the closed-form normal equation.

The normal equation solves for the optimal weights directly:

    w = (X^T X + λI)^{-1} X^T y

where λI is an optional ridge (L2) regularisation term that prevents
singular-matrix problems and shrinks coefficients.
"""

import numpy as np


class LinearRegression:
    """Ordinary least squares linear regression with optional ridge penalty.

    Implemented purely in NumPy — no external ML library. Demonstrates the
    closed-form solution to the least-squares problem.
    """

    def __init__(self, ridge: float = 1e-6):
        self.ridge = ridge
        self.weights = None
        self.intercept_ = 0.0
        self._feature_names = None

    def fit(self, X, y, feature_names=None):
        """Fit the model via the normal equation.

        Parameters
        ----------
        X : (n_samples, n_features) array of inputs.
        y : (n_samples,) array of target values.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n = len(y)

        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if len(y) != len(X):
            raise ValueError("X and y must have the same number of rows")

        self._feature_names = feature_names or [
            f"feature_{i}" for i in range(X.shape[1])
        ]

        # Add intercept column of ones.
        ones = np.ones((n, 1))
        Xb = np.hstack([ones, X])

        # Normal equation with ridge regularisation.
        A = Xb.T @ Xb
        A.flat[:: A.shape[1] + 1] += self.ridge  # add λ to diagonal
        sol = np.linalg.solve(A, Xb.T @ y)

        self.intercept_ = sol[0]
        self.weights = sol[1:]
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return self.intercept_ + X @ self.weights

    def score(self, X, y):
        """Return the coefficient of determination R²."""
        y = np.asarray(y, dtype=float).ravel()
        pred = self.predict(X)
        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1.0 - ss_res / (ss_tot + 1e-12)
