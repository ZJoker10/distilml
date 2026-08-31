"""Bundled sample datasets so the demo runs offline with zero setup."""

import numpy as np

from ..models.linear_regression import LinearRegression
from ..models.logistic_regression import LogisticRegression


def load_housing(n=200, noise=0.15, seed=42):
    """Synthetic house-price regression dataset.

    price = 3*size + 2*rooms^0.5 - 0.5*age + noise
    """
    rng = np.random.default_rng(seed)
    size = rng.uniform(30, 120, n)          # m²
    rooms = rng.integers(1, 6, n)           # bedrooms
    age = rng.uniform(0, 60, n)             # years
    X = np.column_stack([size, rooms, age])
    y = 3 * size + 2 * np.sqrt(rooms) - 0.5 * age + \
        rng.normal(0, noise * 3 * size, n)
    features = ["size_m2", "bedrooms", "age_years"]
    return X, y, features


def load_customer_churn(n=300, seed=7):
    """Synthetic binary classification dataset (customer churn).

    Churn is likelier when tenure is low, monthly spend is low and the
    customer made many support calls. Classes are only mildly overlapping so
    a sensible model should learn a clear boundary.
    """
    rng = np.random.default_rng(seed)
    tenure = rng.uniform(0, 60, n)                 # months
    monthly = rng.uniform(10, 120, n)              # dollars
    support_calls = rng.integers(0, 10, n)         # last-month calls
    # Clearer logit separability.
    logit = -3.0 + 0.09 * tenure + 0.03 * monthly - 0.5 * support_calls
    prob = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(0, 1, n) < prob).astype(int)
    X = np.column_stack([tenure, monthly, support_calls])
    features = ["tenure_months", "monthly_spend", "support_calls"]
    return X, y, features


def load_iris_simple(n_per_class=40, seed=5):
    """Synthetic 3-class dataset resembling Iris (blobs in 4D)."""
    from numpy.random import default_rng
    rng = default_rng(seed)
    X_list, y_list = [], []
    centers = [
        np.array([5.0, 3.4, 1.5, 0.2]),
        np.array([5.9, 2.8, 4.2, 1.3]),
        np.array([6.6, 3.0, 5.6, 2.1]),
    ]
    for ci, c in enumerate(centers):
        X_list.append(c + rng.normal(0, 0.35, (n_per_class, 4)))
        y_list.append(np.full(n_per_class, ci))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    features = ["sepal_len", "sepal_wid", "petal_len", "petal_wid"]
    return X, y, features


DATASETS = {
    "housing": {
        "task": "regression",
        "loader": load_housing,
        "description": "Synthetic housing: predict price from size, bedrooms, age.",
    },
    "churn": {
        "task": "classification",
        "loader": load_customer_churn,
        "description": "Synthetic customer churn: binary yes/no.",
    },
    "iris": {
        "task": "classification",
        "loader": load_iris_simple,
        "description": "3-class synthetic flower classification.",
    },
}
