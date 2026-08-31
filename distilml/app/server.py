"""Flask web application for the distilML interactive dashboard.

Run with:
    python -m distilml.app.server
or:
    from distilml.app.server import app

Endpoints:
  GET  /                        -> dashboard HTML
  POST /api/train               -> train a selected model and return results
  POST /api/explain             -> explain a trained model (PDP etc.)
  GET  /api/datasets            -> list of bundled datasets
"""

import json
import traceback

import numpy as np
from flask import Flask, jsonify, request

from ..datasets import DATASETS
from ..models import LinearRegression, LogisticRegression, MLP, DecisionTree
from ..metrics import (
    accuracy, precision_recall_f1, confusion_matrix,
    mean_squared_error, mean_absolute_error, r2_score, train_test_split,
)
from ..explain import feature_importance, partial_dependence, coefficient_table

MODEL_FACTORY = {
    "linear": {"make": lambda **kw: LinearRegression(), "task": "regression"},
    "logistic": {"make": lambda **kw: LogisticRegression(
        lr=kw.get("lr", 0.05), epochs=kw.get("epochs", 2000)),
        "task": "classification"},
    "mlp": {"make": lambda **kw: MLP(
        hidden_size=kw.get("hidden", 16), lr=kw.get("lr", 0.2),
        epochs=kw.get("epochs", 1500)), "task": "classification"},
    "tree": {"make": lambda **kw: DecisionTree(
        max_depth=kw.get("max_depth", 5), task="classification"),
        "task": "classification"},
    "tree_reg": {"make": lambda **kw: DecisionTree(
        max_depth=kw.get("max_depth", 5), task="regression"),
        "task": "regression"},
}

MODEL_TASKS = {k: v["task"] for k, v in MODEL_FACTORY.items()}

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# Persistent in-memory state for a single training run.
_STATE = {"model": None, "task": None, "X": None, "y": None,
          "features": None, "trained_model_name": None}


def _load_dataset(name):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")
    meta = DATASETS[name]
    X, y, features = meta["loader"]()
    return X, y, features, meta


@app.get("/api/datasets")
def list_datasets():
    return jsonify({
        name: {"task": m["task"], "description": m["description"]}
        for name, m in DATASETS.items()
    })


@app.post("/api/train")
def train():
    try:
        body = request.get_json(force=True)
        ds = body.get("dataset", "housing")
        model_name = body.get("model", "linear")
        params = body.get("params", {})

        X, y, features, meta = _load_dataset(ds)
        task = meta["task"]

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=0)

        if model_name not in MODEL_FACTORY:
            return jsonify({"error": f"Unknown model: {model_name}"}), 400

        model_task = MODEL_FACTORY[model_name]["task"]
        if model_task != task:
            return jsonify({
                "error": f"Model '{model_name}' is for {model_task} tasks, "
                         f"but dataset '{ds}' is {task}."
            }), 400

        factory = MODEL_FACTORY[model_name]["make"]
        model = factory(**params)

        model.fit(X_tr, y_tr, feature_names=features)
        _STATE.update(model=model, task=task, X=X, y=y, features=features,
                      trained_model_name=model_name)

        train_pred = model.predict(X_tr)
        test_pred = model.predict(X_te)

        result = {
            "dataset": ds,
            "model": model_name,
            "task": task,
            "params": params,
            "n_samples": int(len(y)),
            "n_features": int(X.shape[1]),
        }

        if task == "regression":
            result["metrics"] = {
                "train_r2": r2_score(y_tr, train_pred),
                "test_r2": r2_score(y_te, test_pred),
                "train_mae": mean_absolute_error(y_tr, train_pred),
                "test_mae": mean_absolute_error(y_te, test_pred),
                "train_mse": mean_squared_error(y_tr, train_pred),
                "test_mse": mean_squared_error(y_te, test_pred),
            }
        else:
            result["metrics"] = {
                "train_accuracy": accuracy(y_tr, train_pred),
                "test_accuracy": accuracy(y_te, test_pred),
            }
            cm, classes = confusion_matrix(y_te, test_pred)
            result["confusion_matrix"] = {
                "matrix": cm.tolist(),
                "classes": [str(c) for c in classes],
            }
            result["per_class"] = precision_recall_f1(y_te, test_pred)

        # Loss curve for gradient-based models.
        loss_hist = getattr(model, "loss_history", None)
        if loss_hist:
            result["loss_curve"] = loss_hist

        # Feature importance.
        try:
            imp, names = feature_importance(model, features)
            result["feature_importance"] = {
                "names": [str(n) for n in names],
                "values": imp.tolist(),
            }
        except Exception:
            result["feature_importance"] = None

        # Linear coefficients.
        try:
            coeff = coefficient_table(model, features)
            result["coefficients"] = coeff
        except Exception:
            result["coefficients"] = None

        # Tree rules.
        if model_name in ("tree", "tree_reg") and hasattr(model, "get_rules"):
            try:
                rules = model.get_rules()
                result["rules"] = rules[:20]
            except Exception:
                result["rules"] = None

        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.post("/api/explain")
def explain():
    try:
        if _STATE["model"] is None:
            return jsonify({"error": "Train a model first"}), 400
        body = request.get_json(force=True)
        feature_idx = int(body.get("feature_idx", 0))
        X = _STATE["X"]
        model = _STATE["model"]
        feature = _STATE["features"][feature_idx]

        grid, mean_pred = partial_dependence(model, X, feature_idx)
        return jsonify({
            "feature": feature,
            "grid": grid.tolist(),
            "mean_prediction": mean_pred.tolist(),
        })
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.get("/")
def index():
    return _serve_html()


def _serve_html():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    html_path = os.path.join(here, "templates", "index.html")
    with open(html_path) as f:
        return f.read()


def main():
    """Console entry point."""
    app.run(host="127.0.0.1", port=8787, debug=False)


if __name__ == "__main__":
    main()
