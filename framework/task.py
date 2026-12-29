"""The task definition: everything that makes one ML problem different from another."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

from .space import MODELS

# metric name -> (scikit-learn scorer, sign). sign -1 means lower is better.
METRICS = {
    "classification": {
        "accuracy": ("accuracy", 1),
        "balanced_accuracy": ("balanced_accuracy", 1),
        "f1_macro": ("f1_macro", 1),
    },
    # These need a positive class, so they only work with two classes.
    "binary": {
        "f1": ("f1", 1),
        "precision": ("precision", 1),
        "recall": ("recall", 1),
        "roc_auc": ("roc_auc", 1),
    },
    "regression": {
        "r2": ("r2", 1),
        "rmse": ("neg_root_mean_squared_error", -1),
        "mae": ("neg_mean_absolute_error", -1),
    },
}


def metric_info(problem: str, name: str) -> tuple[str, int]:
    known = dict(METRICS[problem])
    if problem == "classification":
        known.update(METRICS["binary"])
    if name not in known:
        raise ValueError(f"Unknown {problem} metric '{name}'. Choose from {sorted(known)}")
    return known[name]


@dataclass
class Task:
    name: str
    description: str
    data: str                       # CSV path relative to the task file, or "sklearn:<name>"
    problem: str                    # "classification" or "regression"
    metric: str
    target: str = "target"
    separator: str = ","
    drop: list = field(default_factory=list)
    target_rule: dict | None = None   # e.g. {"op": "<", "value": 10} makes a yes/no target
    positive_label: object = None     # two-class text labels: which one counts as 1
    constraints: list = field(default_factory=list)  # e.g. [{"metric": "recall", "min": 0.75}]
    allowed_models: list | None = None
    budget: int = 10
    cv_folds: int = 5
    cv_repeats: int = 1
    test_size: float = 0.2
    folder: str = "."

    def __post_init__(self):
        if self.problem not in ("classification", "regression"):
            raise ValueError("problem must be 'classification' or 'regression'")
        metric_info(self.problem, self.metric)
        for c in self.constraints:
            metric_info(self.problem, c["metric"])
            if not ({"min", "max"} & set(c)):
                raise ValueError(f"Constraint {c} needs a 'min' or a 'max'")
        available = [m for m, spec in MODELS.items() if self.problem in spec["estimators"]]
        if self.allowed_models is None:
            self.allowed_models = available
        unknown = set(self.allowed_models) - set(available)
        if unknown or not self.allowed_models:
            raise ValueError(f"allowed_models must come from {available}, got {self.allowed_models}")
        if self.budget < 1:
            raise ValueError("budget must be at least 1")

    @classmethod
    def load(cls, path) -> "Task":
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(raw) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown fields in {path.name}: {sorted(unknown)}")
        raw["folder"] = str(path.parent)
        return cls(**raw)
