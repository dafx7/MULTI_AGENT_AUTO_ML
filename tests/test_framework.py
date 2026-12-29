"""Run with:  python -m unittest discover tests"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import ClassicalAgent  # noqa: E402
from framework import BudgetError, Decision, Experiment, Strategy, Task, run_strategy  # noqa: E402

LINEAR = {"model": "linear", "params": {}}


def wine(**changes):
    settings = dict(name="t", description="d", data="sklearn:wine", problem="classification",
                    metric="f1_macro", budget=3, cv_folds=3)
    return Task(**{**settings, **changes})


class FrameworkTests(unittest.TestCase):
    def test_budget_is_enforced(self):
        e = Experiment(wine(budget=1))
        e.train(LINEAR)
        with self.assertRaises(BudgetError):
            e.train({"model": "knn"})

    def test_illegal_and_repeated_configs_cost_no_run(self):
        e = Experiment(wine())
        e.train(LINEAR)
        for bad in (LINEAR, {"model": "gpt"}, {"model": "knn", "params": {"n_neighbors": 4}},
                    {"model": "knn", "params": {"depth": 1}}, {"model": "knn", "params": [1]}, "knn", None):
            with self.assertRaises(ValueError):
                e.train(bad)
        self.assertEqual((e.runs_left, e.rejected), (2, 7))

    def test_strategy_that_only_errs_is_stopped(self):
        class Broken(Strategy):
            def decide(self, briefing, history, last_error):
                return Decision("train", {"model": "nope"})
        result = run_strategy(Broken(), Experiment(wine()), max_rejected=5)
        self.assertEqual((result["runs_used"], result["rejected"], result["test"]), (0, 5, None))

    def test_test_set_is_scored_once(self):
        e = Experiment(wine())
        e.train(LINEAR)
        self.assertIn("f1_macro", e.finish()["test"])
        with self.assertRaises(BudgetError):
            e.finish()
        with self.assertRaises(BudgetError):
            e.train({"model": "knn"})

    def test_lower_is_better_metrics_rank_correctly(self):
        e = Experiment(wine(data="sklearn:diabetes", problem="regression", metric="rmse"))
        e.train(LINEAR)
        e.train({"model": "knn", "params": {"n_neighbors": 1}})
        self.assertGreater(e.history[1]["validation"]["rmse"], e.history[0]["validation"]["rmse"])
        self.assertEqual(e.best()["run"], 1)

    def test_constraint_beats_score(self):
        e = Experiment(wine(data="sklearn:breast_cancer", metric="precision",
                            constraints=[{"metric": "recall", "min": 0.75}]))
        base = {"config": {}, "reason": ""}
        e.history = [{**base, "run": 1, "validation": {"precision": 0.9, "recall": 0.5}},
                     {**base, "run": 2, "validation": {"precision": 0.6, "recall": 0.8}}]
        self.assertEqual(e.best()["run"], 2)

    def test_messy_csv_with_text_labels(self):
        rng = np.random.default_rng(0)
        n = 120
        x = rng.normal(size=n)
        frame = pd.DataFrame({"x": x, "city": rng.choice(["a", "b", None], n), "empty": np.nan,
                              "label": np.where(x + rng.normal(size=n) > 0, "yes", "no")})
        frame.loc[::7, "x"] = np.nan
        with tempfile.TemporaryDirectory() as folder:
            frame.to_csv(Path(folder) / "d.csv", index=False)
            spec = dict(name="messy", description="d", data="d.csv", problem="classification",
                        target="label", positive_label="yes", metric="f1", cv_folds=3)
            (Path(folder) / "t.json").write_text(json.dumps(spec))
            log = Path(folder) / "log.jsonl"
            result = run_strategy(ClassicalAgent(), Experiment(Task.load(Path(folder) / "t.json"), log_path=log))
            events = [json.loads(line)["event"] for line in log.read_text().splitlines()]
        self.assertGreater(result["test"]["f1"], 0.5)
        self.assertEqual((events[0], events[-1]), ("start", "finish"))

    def test_bad_task_files_are_refused(self):
        for bad in ({"metric": "rmse"}, {"problem": "poetry"}, {"allowed_models": ["gpt"]},
                    {"constraints": [{"metric": "recall"}]}, {"budget": 0}):
            with self.assertRaises(ValueError):
                wine(**bad)


if __name__ == "__main__":
    unittest.main()
