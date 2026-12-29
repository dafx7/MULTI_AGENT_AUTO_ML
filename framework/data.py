"""Loading, splitting and describing data. Nothing here is specific to one problem."""
from __future__ import annotations

import operator
from pathlib import Path

import pandas as pd
from sklearn import datasets
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge, "==": operator.eq}


def load(task) -> tuple[pd.DataFrame, pd.Series]:
    if task.data.startswith("sklearn:"):
        bunch = getattr(datasets, "load_" + task.data.split(":", 1)[1])(as_frame=True)
        frame = bunch.data.assign(**{task.target: bunch.target})
    else:
        frame = pd.read_csv(Path(task.folder) / task.data, sep=task.separator)
    missing = {task.target, *task.drop} - set(frame.columns)
    if missing:
        raise ValueError(f"Columns not found in the data: {sorted(missing)}")
    frame = frame.dropna(subset=[task.target])
    y = frame[task.target]
    X = frame.drop(columns=[task.target, *task.drop])
    if task.target_rule:
        y = OPS[task.target_rule["op"]](y, task.target_rule["value"]).astype(int)
    elif task.positive_label is not None:
        if task.positive_label not in set(y):
            raise ValueError(f"positive_label {task.positive_label!r} is not in the target column")
        y = (y == task.positive_label).astype(int)
    return X, y


def split(task, X, y, seed):
    stratify = y if task.problem == "classification" else None
    return train_test_split(X, y, test_size=task.test_size, stratify=stratify, random_state=seed)


def pipeline(estimator):
    """Preprocessing is refitted inside every fold, so validation rows never leak into it."""
    numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    text = make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                         OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    columns = make_column_transformer(
        (numeric, make_column_selector(dtype_include="number")),
        (text, make_column_selector(dtype_exclude="number")),
    )
    return make_pipeline(columns, estimator)


def profile(task, X, y) -> dict:
    """What a strategy may observe about the training data before it runs anything."""
    numeric = X.select_dtypes("number").shape[1]
    info = {
        "rows": len(X),
        "numeric_features": numeric,
        "categorical_features": X.shape[1] - numeric,
        "missing_share": round(float(X.isna().mean().mean()), 4),
    }
    if task.problem == "classification":
        shares = y.value_counts(normalize=True)
        info["classes"] = len(shares)
        info["smallest_class_share"] = round(float(shares.min()), 4)
    else:
        info["target_mean"] = round(float(y.mean()), 4)
        info["target_std"] = round(float(y.std()), 4)
    return info
