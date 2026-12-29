"""The environment. It is the only place where models are trained and scored."""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import get_scorer
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_validate

from . import data, space
from .task import Task, metric_info


class BudgetError(RuntimeError):
    """Raised when a strategy tries to act after its budget is used or the experiment is closed."""


class Experiment:
    def __init__(self, task: Task, seed: int = 0, log_path=None):
        self.task, self.seed = task, seed
        X, y = data.load(task)
        self._X, self._X_test, self._y, self._y_test = data.split(task, X, y, seed)
        self.profile = data.profile(task, self._X, self._y)
        self.history: list[dict] = []
        self.rejected = 0
        self.closed = False
        self._metrics = list(dict.fromkeys([task.metric, *(c["metric"] for c in task.constraints)]))
        self._log_path = Path(log_path) if log_path else None
        if self._log_path:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_path.write_text("", encoding="utf-8")
        self._log("start", task=task.name, seed=seed, budget=task.budget, profile=self.profile)

    # ---- what a strategy can observe -------------------------------------------------
    @property
    def runs_left(self) -> int:
        return self.task.budget - len(self.history)

    def briefing(self) -> dict:
        """The goal, the rules and the data summary. The same for every strategy."""
        t = self.task
        return {
            "goal": t.description, "problem": t.problem, "metric": t.metric,
            "higher_is_better": metric_info(t.problem, t.metric)[1] == 1,
            "constraints": t.constraints, "budget": t.budget, "data": self.profile,
            "models": {m: space.options(m, t.problem) for m in t.allowed_models},
        }

    # ---- what a strategy can do ------------------------------------------------------
    def train(self, config: dict, reason: str = "") -> dict:
        """Cross-validate one configuration. Uses one run, unless the configuration is illegal."""
        if self.closed or self.runs_left <= 0:
            raise BudgetError("No training runs left")
        try:
            config = space.complete(config, self.task.problem, self.task.allowed_models)
            if any(r["config"] == config for r in self.history):
                raise ValueError("This configuration was already trained")
        except ValueError as error:
            self.rejected += 1
            self._log("rejected", config=config, error=str(error), reason=reason)
            raise
        t = self.task
        folds = RepeatedStratifiedKFold if t.problem == "classification" else RepeatedKFold
        cv = folds(n_splits=t.cv_folds, n_repeats=t.cv_repeats, random_state=self.seed)
        scorers = {m: metric_info(t.problem, m)[0] for m in self._metrics}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = cross_validate(data.pipeline(space.build(config, t.problem, self.seed)),
                                 self._X, self._y, cv=cv, scoring=scorers,
                                 return_train_score=True, error_score="raise")
        def natural(part, m):
            return round(float(np.mean(out[f"{part}_{m}"])) * metric_info(t.problem, m)[1], 4)
        record = {
            "run": len(self.history) + 1, "config": config, "reason": reason,
            "validation": {m: natural("test", m) for m in self._metrics},
            "training": {m: natural("train", m) for m in self._metrics},
            "fold_std": round(float(np.std(out[f"test_{t.metric}"])), 4),
            "seconds": round(float(np.sum(out["fit_time"])), 2),
        }
        record["meets_constraints"] = self.violation(record) == 0
        self.history.append(record)
        self._log("run", **record)
        return record

    def finish(self) -> dict:
        """Close the experiment and score the best run on the held-out test set, once."""
        if self.closed:
            raise BudgetError("The experiment is already closed")
        self.closed = True
        best = self.best()
        result = {"best_run": best and best["run"], "runs_used": len(self.history),
                  "rejected": self.rejected, "config": best and best["config"], "test": None}
        if best:
            model = data.pipeline(space.build(best["config"], self.task.problem, self.seed))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(self._X, self._y)
                result["validation"] = best["validation"]
                result["meets_constraints"] = best["meets_constraints"]
                result["test"] = {}
                for m in self._metrics:
                    scorer, sign = metric_info(self.task.problem, m)
                    value = get_scorer(scorer)(model, self._X_test, self._y_test)
                    result["test"][m] = round(float(value) * sign, 4)
        self._log("finish", **result)
        return result

    # ---- ranking ---------------------------------------------------------------------
    def score(self, record) -> float:
        """The main metric turned so that higher is always better."""
        return record["validation"][self.task.metric] * metric_info(self.task.problem, self.task.metric)[1]

    def violation(self, record) -> float:
        total = 0.0
        for c in self.task.constraints:
            value = record["validation"][c["metric"]]
            total += max(0.0, c.get("min", value) - value) + max(0.0, value - c.get("max", value))
        return total

    def best(self) -> dict | None:
        """Runs that meet the constraints win. Otherwise the closest one does."""
        return max(self.history, key=lambda r: (-self.violation(r), self.score(r)), default=None)

    def _log(self, event, **fields):
        if self._log_path:
            row = {"event": event, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
            with self._log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
