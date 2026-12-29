"""Run with:  python -m unittest discover tests"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from framework import Experiment, Task, run_strategy  # noqa: E402
from run import STRATEGIES  # noqa: E402
from web import app as web  # noqa: E402


OFFLINE = ("classical", "random")  # test_llm.py covers the LLM strategies with a fake LLM


def click(**options):
    """Press a step button and wait until the step is done."""
    web.step(**options)
    web.current.worker.join()
    return web.current.html


class WebTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        runs = patch.object(run, "RUNS", Path(folder.name))
        runs.start()
        self.addCleanup(runs.stop)
        web.current = None
        web.finished.clear()

    def test_clicking_through_gives_the_same_result_as_run_py(self):
        for strategy in OFFLINE:
            expected = run_strategy(STRATEGIES[strategy](0), Experiment(Task.load(ROOT / "tasks/wine_type.json")))
            html = web.start("wine_type", strategy).body.decode()
            clicks = 0
            while web.current.result is None:
                self.assertNotIn("held-out test", html)
                html = click()
                clicks += 1
                self.assertLess(clicks, 40)
            self.assertIn("held-out test", html)
            self.assertEqual(web.current.result, expected)
            click()  # a late click must not finish twice
        self.assertEqual(len(web.finished), len(OFFLINE))

    def test_bad_requests_are_refused(self):
        for request in (web.step, web.progress):
            with self.assertRaises(HTTPException):
                request()
        for task, strategy in (("../data/x", "classical"), ("wine_type", "gpt")):
            with self.assertRaises(HTTPException):
                web.start(task, strategy)


if __name__ == "__main__":
    unittest.main()
