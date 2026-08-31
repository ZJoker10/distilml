"""Unit tests for the from-scratch models, metrics and explainability."""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from distilml.models import LinearRegression, LogisticRegression, MLP, DecisionTree
from distilml.metrics import (
    accuracy, mean_squared_error, r2_score, train_test_split, confusion_matrix,
)
from distilml.explain import feature_importance, partial_dependence
from distilml.datasets import load_housing, load_customer_churn, load_iris_simple


def test_linear_regression_recovers_true_coefficients():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, (200, 3))
    true_w = np.array([2.5, -1.0, 0.5])
    y = X @ true_w + 3.0 + rng.normal(0, 0.01, 200)
    model = LinearRegression().fit(X, y)
    assert np.allclose(model.weights, true_w, atol=0.05)
    assert model.score(X, y) > 0.99


def test_linear_regression_ridge_handles_singular():
    # Duplicate column -> singular matrix; ridge should still converge.
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([1.0, 2.0, 3.0, 4.0])
    model = LinearRegression(ridge=1e-3).fit(X, y)
    assert model.weights.size == 1


def test_logistic_regression_separates_classes():
    X, y, _ = load_customer_churn(n=200, seed=1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, seed=0)
    model = LogisticRegression(epochs=5000, lr=0.05).fit(Xtr, ytr)
    assert model.score(Xte, yte) >= 0.8


def test_logistic_regression_multiclass():
    X, y, _ = load_iris_simple(n_per_class=30, seed=2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, seed=0)
    model = LogisticRegression(lr=0.05, epochs=4000).fit(Xtr, ytr)
    assert model.score(Xte, yte) > 0.85


def test_mlp_learns_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
    y = np.array([0, 1, 1, 0])
    # Replicate for a small batch effect.
    Xr = np.tile(X, (50, 1))
    yr = np.tile(y, 50)
    model = MLP(hidden_size=8, lr=0.5, epochs=1000, seed=1).fit(Xr, yr)
    assert model.score(X, y) >= 0.9


def test_decision_tree_classifies_blobs():
    X, y, _ = load_iris_simple(n_per_class=30, seed=2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, seed=0)
    model = DecisionTree(max_depth=4, task="classification").fit(Xtr, ytr)
    assert model.score(Xte, yte) > 0.8
    rules = model.get_rules()
    assert len(rules) > 0
    imp = model.feature_importances()
    assert abs(imp.sum() - 1.0) < 1e-9


def test_metrics_consistency():
    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    assert accuracy(y_true, y_pred) == 0.8
    cm, classes = confusion_matrix(y_true, y_pred)
    assert cm.shape == (2, 2)
    assert r2_score([1, 2, 3], [1, 2, 3]) == 1.0


def test_partial_dependence_shape():
    X, y, _ = load_housing(n=100, seed=3)
    model = LinearRegression().fit(X, y)
    grid, mean_pred = partial_dependence(model, X, 0, grid_points=20)
    assert len(grid) == 20
    assert len(mean_pred) == 20
    assert np.all(np.diff(grid) > 0)


def test_feature_importance_normalised():
    X, y, _ = load_housing(n=100, seed=4)
    model = LinearRegression().fit(X, y)
    imp, names = feature_importance(model)
    assert abs(imp.sum() - 1.0) < 1e-9
    assert len(names) == X.shape[1]
