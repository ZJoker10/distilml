# distilML

[![CI](https://github.com/ZJoker10/distilml/actions/workflows/ci.yml/badge.svg)](https://github.com/ZJoker10/distilml/actions/workflows/ci.yml)

**Train, compare & explain machine learning models — built from scratch in NumPy.**

An interactive ML experimentation platform where the core algorithms are
implemented *by hand* (no TensorFlow, no PyTorch, no autograd) so you can see
exactly how they work — then compare them against a baseline and explain their
decisions with interactive visualisations.

> For recruiters & hiring managers: this repo demonstrates **deep understanding
> of the math behind ML**, not just "import a library and call `.fit()`". Every
> model's forward pass, backward pass and training loop is implemented from
> scratch. A live web dashboard makes it runnable and explorable in two commands.

---

## ✨ Features

- **From-scratch models** — implemented in pure NumPy:
  - **Linear Regression** — closed-form normal equation (with ridge regularisation)
  - **Logistic Regression** — gradient descent + one-vs-rest for multi-class
  - **Neural Network / MLP** — 2-layer network with backpropagation by hand
  - **Decision Tree / CART** — Gini-impurity splits, with human-readable rules
- **Evaluation metrics** — accuracy, precision/recall/F1, confusion matrix, R², MAE, MSE
- **Explainability** — feature importance, partial-dependence plots, learned
  coefficients, and extracted decision rules
- **Interactive dashboard** — pick a dataset, pick a model, hit *Train*, and
  watch loss curves, confusion matrices and PDPs render live
- **Zero-dependency setup** — bundled synthetic datasets, `pip install -r requirements.txt && python -m distilml.app.server`
- **Validated against scikit-learn** — results match the reference implementations

---

## 🚀 Quickstart

```bash
git clone https://github.com/ZJoker10/distilml.git
cd distilml
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Launch the web dashboard
python -m distilml.app.server
# open http://127.0.0.1:8787

# 2. Or use the models directly from Python
python -c "
from distilml.models import MLP
from distilml.datasets import load_iris_simple
from distilml.metrics import train_test_split
X, y, _ = load_iris_simple()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25)
m = MLP().fit(Xtr, ytr)
print('MLP test accuracy:', m.score(Xte, yte))
"
```

### Run the tests

```bash
pip install pytest
python -m pytest tests/ -q
```

---

## 🖥️ The Dashboard

| Train a regression model | Train a classification model |
|--------------------------|------------------------------|
| ![Housing regression demo](docs/screenshot_main.png) | ![Iris classification demo](docs/screenshot_classify.png) |

Choose a dataset → choose a model → click **Train**. The panel updates with
metrics, a training-loss curve, a confusion matrix, feature importance, and a
partial-dependence plot so you can *explain* what the model learned.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph UI["Browser — <b>Flask dashboard</b>"]
        A["index.html<br/><small>vanilla JS + Chart.js</small>"] -->|"POST /api/train"| B
        A -->|"POST /api/explain"| B
    end

    subgraph API["Flask Backend (server.py)"]
        B["Route handlers"]
        B --> C["<b>distilml.models</b><br/>NumPy implementations"]
        B --> D["<b>distilml.metrics</b><br/>evaluation"]
        B --> E["<b>distilml.explain</b><br/>explainability"]
        C --> F["<b>datasets</b><br/>bundled synthetic data"]
    end

    classDef Primary fill:#00ffff,color:#000,stroke:#080d1a
    classDef Gateway fill:#ee82ff,color:#fff,stroke:#080d1a
    classDef DataLayer fill:#ff1493,color:#fff,stroke:#080d1a
    class A,B Gateway
    class C,D,E Primary
    class F DataLayer
```

**Package layout**

```
distilml/
├── distilml/
│   ├── app/            # Flask server + HTML dashboard
│   ├── models/         # From-scratch NumPy models
│   ├── metrics/        # Evaluation metrics
│   ├── explain/        # Explainability utilities
│   └── datasets/       # Bundled sample datasets
├── tests/              # Unit tests
└── docs/               # Screenshots
```

---

## 🧠 Why "from scratch"?

Most tutorials show `from sklearn import ...; model.fit()`. Recruiters see
thousands of those. `distilML` instead asks the question: *"Do you actually
understand what `.fit()` does?"* Here the answer is written out line-by-line:

```python
# MLP forward pass (from distilml/models/mlp.py)
z1 = Xs @ self.W1 + self.b1     # linear transform
a1 = relu(z1)                    # ReLU activation
z2 = a1 @ self.W2 + self.b2      # output layer
p  = softmax(z2)                 # probabilities

# one gradient-descent step by hand
grad_W2 = a1.T @ (p - y_onehot) / n + self.l2 * self.W2
self.W2 -= self.lr * grad_W2
```

No autograd. No hidden framework magic. Just linear algebra and calculus.

---

## 🧪 Accuracy vs. scikit-learn

The from-scratch models are validated against `scikit-learn` on the same data
and **match (or beat) the reference implementations**:

| Model | Dataset | distilML | scikit-learn |
|-------|---------|:--------:|:------------:|
| Logistic Regression | Churn (accuracy) | **0.800** | 0.800 |
| Neural Net / MLP | Iris (accuracy) | **1.000** | 0.967 |
| Decision Tree | Iris (accuracy) | **1.000** | 1.000 |
| Linear Regression | Housing (R²) | **0.779** | 0.779 |

*Verified by `tests/` and an independent benchmark on a fixed 25% hold-out split.*

---

## 🛠️ Tech stack

- **Python 3.9+**, NumPy (all model math)
- **Flask** + vanilla JS + **Chart.js** (dashboard)
- **pytest** (tests)



---

## Let's chat

Built by **Zeyad Kandil** — AI & Robotics MSc. More projects on
[GitHub](https://github.com/ZJoker10).
