"""Bundled datasets package."""

from .loader import load_housing, load_customer_churn, load_iris_simple, DATASETS

__all__ = ["load_housing", "load_customer_churn", "load_iris_simple", "DATASETS"]
