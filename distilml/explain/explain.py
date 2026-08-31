"""Model explainability utilities.

Provides post-hoc explanations for the from-scratch models:
  - Feature importance (from model coefficients or tree splits)
  - Partial dependence plots (how the prediction varies with one feature)
  - Coarse PDP via marginalised predictions over a grid of values
"""

import numpy as np
from ..metrics.metrics import EPS


def feature_importance(model, feature_names=None):
    """Return a normalised importance vector for the model's features."""
    names = feature_names or getattr(model, "_feature_names", None) or []
    if hasattr(model, "feature_importances"):
        imp = np.asarray(model.feature_importances(), dtype=float)
        if imp.sum() > 0:
            imp = imp / imp.sum()
        return imp, names
    if hasattr(model, "weights") and model.weights is not None:
        w = np.abs(np.asarray(model.weights, dtype=float))
        if w.sum() > 0:
            w = w / w.sum()
        return w, names
    raise ValueError("Model does not expose interpretable coefficients")


def partial_dependence(model, X, feature_idx, grid_points=25, n_samples=200):
    """Estimate PDP of `feature_idx` by averaging predictions over a grid.

    Returns (grid_values, average_predictions).
    """
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(0)
    # Subsample rows for speed.
    if len(X) > n_samples:
        rows = rng.choice(len(X), n_samples, replace=False)
        X_sub = X[rows]
    else:
        X_sub = X

    vals = np.linspace(X[:, feature_idx].min(), X[:, feature_idx].max(),
                       grid_points)
    means = []
    for v in vals:
        X_pert = X_sub.copy()
        X_pert[:, feature_idx] = v
        preds = model.predict(X_pert)
        means.append(float(np.mean(preds)))
    return vals, np.array(means)


def coefficient_table(model, feature_names=None):
    """Return a list of {feature, coefficient} rows for linear models."""
    names = feature_names or getattr(model, "_feature_names", None) or []
    if not hasattr(model, "weights") or model.weights is None:
        raise ValueError("Model has no linear coefficients")
    coeffs = model.weights
    return [
        {"feature": names[i] if i < len(names) else f"feature_{i}",
         "coefficient": float(coeffs[i])}
        for i in range(len(coeffs))
    ]
