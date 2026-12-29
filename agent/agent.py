"""Version A: the classical agent. Fixed rules, no LLM.

Goal:         the best validation score that meets the task's constraints
Environment:  framework.Experiment (data summary, past runs, runs left)
Actions:      train a configuration, or finish early

The rules never mention a particular dataset, so the same agent works on any task file.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from framework import Decision, Strategy  # noqa: E402

ORDER = ["linear", "random_forest", "gradient_boosting", "decision_tree", "knn"]  # which to try first
IMBALANCED = 0.30    # smallest class below this share counts as imbalanced
OVERFIT = 0.15       # training beats validation by more than this fraction
PATIENCE = 3         # tuning runs without improvement before giving up


class ClassicalAgent(Strategy):
    name = "classical"

    def decide(self, briefing, history, last_error):
        self.b, self.runs = briefing, history
        models = [m for m in ORDER if m in briefing["models"]]

        # Rule 1: nothing is known yet, so start with the simplest model as a baseline.
        if not history:
            return self._train(models[0], {}, "Rule 1: no runs yet, so start with a simple baseline")

        # Rule 2: one class is rare or a constraint is missed, so try weighting the classes.
        rare = briefing["data"].get("smallest_class_share", 1) < IMBALANCED
        missed = not any(r["meets_constraints"] for r in history)
        first = history[0]
        if (rare or missed) and first["config"]["params"].get("class_weight") == "none":
            params = {**first["config"]["params"], "class_weight": "balanced"}
            if self._new(first["config"]["model"], params):
                return self._train(first["config"]["model"], params,
                                   "Rule 2: a class is rare or a constraint is missed, so weight the classes")

        # Rule 3: a model family has not been tried, so try it before tuning anything.
        tried = {r["config"]["model"] for r in history}
        for model in models:
            if model not in tried:
                params = {}
                if "class_weight" in briefing["models"][model]:
                    params["class_weight"] = self._best_weighting()
                return self._train(model, params, f"Rule 3: {model} has not been tried yet")

        # Rule 4: tuning has stopped helping, so finish and save the remaining budget.
        ranked = sorted(history, key=self._rank, reverse=True)
        tuning_runs = [r for r in history if r["reason"].startswith(("Rule 5", "Rule 6"))]
        if len(tuning_runs) >= PATIENCE and ranked[0]["run"] <= history[-1]["run"] - PATIENCE:
            return Decision("finish", reason=f"Rule 4: no improvement in the last {PATIENCE} runs")

        # Rules 5 and 6: tune the best run. Simplify it if it overfits, otherwise add capacity.
        for record in ranked:
            overfits = self._gap(record) > OVERFIT
            first_step, second_step = (-1, 1) if overfits else (1, -1)
            for step in (first_step, second_step):
                params = self._neighbour(record["config"], step)
                if params:
                    rule = "Rule 5: overfitting" if overfits else "Rule 6: not overfitting"
                    move = "simplify" if step < 0 else "add capacity to"
                    detour = "" if step == first_step else ", as the usual direction is used up"
                    return self._train(record["config"]["model"], params,
                                       f"{rule} (gap {self._gap(record):.0%}): {move} run {record['run']}{detour}")

        return Decision("finish", reason="Every nearby configuration has been tried")

    # ---- helpers -----------------------------------------------------------------------
    @staticmethod
    def _train(model, params, reason):
        return Decision("train", {"model": model, "params": params}, reason)

    def _score(self, record):
        value = record["validation"][self.b["metric"]]
        return value if self.b["higher_is_better"] else -value

    def _rank(self, record):
        shortfall = 0.0
        for c in self.b["constraints"]:
            value = record["validation"][c["metric"]]
            shortfall += max(0.0, c.get("min", value) - value) + max(0.0, value - c.get("max", value))
        return (-shortfall, self._score(record))

    def _gap(self, record):
        metric = self.b["metric"]
        train, valid = record["training"][metric], record["validation"][metric]
        return abs(train - valid) / max(abs(valid), 1e-9)

    def _best_weighting(self):
        weighted = [r for r in self.runs if "class_weight" in r["config"]["params"]]
        return max(weighted, key=self._rank)["config"]["params"]["class_weight"] if weighted else "none"

    def _new(self, model, params):
        return all(r["config"] != {"model": model, "params": params} for r in self.runs)

    def _neighbour(self, config, step):
        """The closest untried setting that is one step simpler (-1) or more complex (+1)."""
        for name, values in self.b["models"][config["model"]].items():
            if name == "class_weight":
                continue
            position = values.index(config["params"][name]) + step
            if 0 <= position < len(values):
                params = {**config["params"], name: values[position]}
                if self._new(config["model"], params):
                    return params
        return None


if __name__ == "__main__":
    from run import main
    main([*sys.argv[1:], "--strategy", "classical"])
