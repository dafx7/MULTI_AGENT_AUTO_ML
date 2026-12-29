"""Run with:  python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from framework import Experiment, Task, run_strategy  # noqa: E402
from run import STRATEGIES  # noqa: E402
from web import app as web  # noqa: E402


class WebTests(unittest.TestCase):
    def setUp(self):
        web.current = None
        web.finished.clear()

    def test_clicking_through_gives_the_same_result_as_run_py(self):
        for strategy in STRATEGIES:
            expected = run_strategy(STRATEGIES[strategy](0), Experiment(Task.load(ROOT / "tasks/wine_type.json")))
            html = web.start("wine_type", strategy).body.decode()
            clicks = 0
            while web.current.result is None:
                self.assertNotIn("held-out test", html)
                html = web.step().body.decode()
                clicks += 1
                self.assertLess(clicks, 40)
            self.assertIn("held-out test", html)
            self.assertEqual(web.current.result, expected)
            web.step()  # a late click must not finish twice
        self.assertEqual(len(web.finished), len(STRATEGIES))

    def test_bad_requests_are_refused(self):
        with self.assertRaises(HTTPException):
            web.step()
        for task, strategy in (("../data/x", "classical"), ("wine_type", "gpt")):
            with self.assertRaises(HTTPException):
                web.start(task, strategy)


if __name__ == "__main__":
    unittest.main()
