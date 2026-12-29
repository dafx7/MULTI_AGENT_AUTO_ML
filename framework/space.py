"""The search space every strategy shares: which models exist and which settings are legal.

Each setting is an ordered list from simplest to most complex model, so a strategy can
"simplify" or "add capacity" without knowing which model it is holding.
"""
from __future__ import annotations

from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MODELS = {
    "linear": {
        "estimators": {"classification": LogisticRegression, "regression": Ridge},
        "params": {"strength": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
        "defaults": {"strength": 1.0},
        "class_weight": True,
    },
    "decision_tree": {
        "estimators": {"classification": DecisionTreeClassifier, "regression": DecisionTreeRegressor},
        "params": {"max_depth": [2, 3, 4, 6, 10, 20], "min_samples_leaf": [40, 20, 10, 5, 1]},
        "defaults": {"max_depth": 4, "min_samples_leaf": 5},
        "class_weight": True,
    },
    "random_forest": {
        "estimators": {"classification": RandomForestClassifier, "regression": RandomForestRegressor},
        "params": {"max_depth": [3, 5, 8, 12, 20], "min_samples_leaf": [20, 10, 5, 2, 1]},
        "defaults": {"max_depth": 12, "min_samples_leaf": 2},
        "class_weight": True,
    },
    "gradient_boosting": {
        "estimators": {"classification": GradientBoostingClassifier, "regression": GradientBoostingRegressor},
        "params": {"max_depth": [1, 2, 3, 5], "learning_rate": [0.01, 0.03, 0.1, 0.3]},
        "defaults": {"max_depth": 3, "learning_rate": 0.1},
        "class_weight": False,
    },
    "knn": {
        "estimators": {"classification": KNeighborsClassifier, "regression": KNeighborsRegressor},
        "params": {"n_neighbors": [75, 45, 25, 15, 7, 3, 1]},
        "defaults": {"n_neighbors": 15},
        "class_weight": False,
    },
}


def options(model: str, problem: str) -> dict:
    """Legal settings for a model on this kind of problem."""
    spec = MODELS[model]
    result = {k: list(v) for k, v in spec["params"].items()}
    if spec["class_weight"] and problem == "classification":
        result["class_weight"] = ["none", "balanced"]
    return result


def complete(config: dict, problem: str, allowed: list) -> dict:
    """Check a proposed configuration and fill in defaults. Raises ValueError with a readable reason."""
    if not isinstance(config, dict) or set(config) - {"model", "params"}:
        raise ValueError('A configuration looks like {"model": "...", "params": {...}}')
    model = config.get("model")
    if model not in allowed:
        raise ValueError(f"Model '{model}' is not allowed. Choose from {allowed}")
    legal = options(model, problem)
    given = config.get("params") or {}
    if not isinstance(given, dict):
        raise ValueError("'params' must be an object of setting names and values")
    params = dict(MODELS[model]["defaults"])
    if "class_weight" in legal:
        params["class_weight"] = "none"
    for key, value in given.items():
        if key not in legal:
            raise ValueError(f"'{model}' has no setting '{key}'. Choose from {sorted(legal)}")
        if isinstance(value, bool) or value not in legal[key]:
            raise ValueError(f"{key}={value!r} is not allowed. Choose from {legal[key]}")
        params[key] = legal[key][legal[key].index(value)]  # 4.0 equals 4, but scikit-learn wants our 4
    return {"model": model, "params": params}


def build(config: dict, problem: str, seed: int):
    """Turn a checked configuration into a scikit-learn estimator."""
    model, params = config["model"], dict(config["params"])
    if params.get("class_weight") == "none":
        params.pop("class_weight")
    if model == "linear":
        strength = params.pop("strength")
        if problem == "classification":
            params.update(C=strength, max_iter=5000)
        else:
            params.update(alpha=1.0 / strength)
    elif model != "knn":
        params["random_state"] = seed
    return MODELS[model]["estimators"][problem](**params)
