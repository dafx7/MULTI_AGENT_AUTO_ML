"""Run with:  python -m unittest discover tests     No API key is needed: the LLM is faked."""
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import run  # noqa: E402
from framework import Experiment, StrategyError, Task, run_strategy  # noqa: E402
from llm.client import LLM  # noqa: E402
from llm.llm_app import PROMPTS, LLMOnly, write_prompt  # noqa: E402
from web import app as web  # noqa: E402

LINEAR = {"model": "linear", "params": {"strength": 1.0, "class_weight": "none"}, "reason": "safe start"}
KNN = {"model": "knn", "params": {"n_neighbors": 15}, "reason": "something different"}
ILLEGAL = {"model": "knn", "params": {"n_neighbors": 4}, "reason": "not a legal value"}


class FakeLLM:
    model = "fake"

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def ask(self, messages):
        self.calls.append(messages)
        return self.answer


def plan(*items):
    return json.dumps({"plan": items})


def wine(**changes):
    return Task(**{**dict(name="t", description="d", data="sklearn:wine", problem="classification",
                          metric="f1_macro", budget=3, cv_folds=3), **changes})


class LLMOnlyTests(unittest.TestCase):
    def test_one_call_and_mistakes_are_lost(self):
        # The fourth item is over the budget and must not replace a rejected one.
        llm = FakeLLM("```json\n" + plan(LINEAR, ILLEGAL, LINEAR, KNN) + "\n```")
        result = run_strategy(LLMOnly("basic", llm), Experiment(wine()))
        self.assertEqual((result["runs_used"], result["rejected"], len(llm.calls)), (1, 2, 1))

    def test_whole_number_written_as_decimal_can_be_trained(self):
        tree = {"model": "decision_tree", "params": {"max_depth": 4.0, "min_samples_leaf": 5.0}}
        result = run_strategy(LLMOnly("basic", FakeLLM(plan(tree))), Experiment(wine()))
        self.assertEqual((result["runs_used"], result["rejected"]), (1, 0))

    def test_malformed_items_are_rejected_not_fatal(self):
        llm = FakeLLM("<think>{maybe}</think>" + plan("knn", {"model": ["knn"]}, KNN))
        result = run_strategy(LLMOnly("guided", llm), Experiment(wine()))
        self.assertEqual((result["runs_used"], result["rejected"]), (1, 2))

    def test_unreadable_answer_stops_without_a_score_but_is_logged(self):
        for answer in ("Try a random forest.", '{"plan": [', '{"plan": []}', '{"steps": []}', plan()):
            with tempfile.TemporaryDirectory() as folder:
                log = Path(folder) / "log.jsonl"
                experiment = Experiment(wine(), log_path=log)
                with self.assertRaises(StrategyError):
                    run_strategy(LLMOnly("basic", FakeLLM(answer)), experiment)
                rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual([row["event"] for row in rows], ["start", "llm", "failed"])
            self.assertEqual((rows[1]["model"], rows[1]["answer"]), ("fake", answer))
            self.assertFalse(experiment.closed)

    def test_both_prompts_hold_the_same_facts(self):
        briefing = Experiment(wine()).briefing()
        for kind in PROMPTS:
            prompt = write_prompt(kind, briefing)
            for value in briefing.values():
                self.assertIn(json.dumps(value), prompt)
        self.assertNotEqual(write_prompt("basic", briefing), write_prompt("guided", briefing))

    def test_command_line_survives_a_plan_with_no_legal_configuration(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(run, "RUNS", Path(folder)), \
                patch.dict(run.STRATEGIES, llm_basic=lambda seed: LLMOnly("basic", FakeLLM(plan(ILLEGAL)))), \
                patch("builtins.print"):
            result = run.main([str(ROOT / "tasks/wine_type.json"), "--strategy", "llm_basic"])
        self.assertEqual((result["runs_used"], result["rejected"]), (0, 1))


def click(**options):
    """Press a step button and wait until the step is done."""
    web.step(**options)
    web.current.worker.join()
    return web.current.html


class DemoPageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        runs = patch.object(run, "RUNS", Path(folder.name))
        runs.start()
        self.addCleanup(runs.stop)
        web.current = None
        web.finished.clear()

    def start(self, answer):
        with patch.dict(run.STRATEGIES, llm_basic=lambda seed: LLMOnly("basic", FakeLLM(answer))):
            web.start("wine_type", "llm_basic")

    def test_plan_is_shown_and_llm_text_is_escaped(self):
        self.start(plan({**LINEAR, "reason": "<script>x</script>"}, ILLEGAL, "knn"))
        html = click()
        self.assertIn("1. The plan", html)
        self.assertNotIn("<script>x", html)
        self.assertIn("this run is lost", click())
        click()
        self.assertIn("The plan is finished", click())
        self.assertEqual(web.current.result["runs_used"], 1)

    def test_page_keeps_working_while_the_llm_is_thinking(self):
        asked, answer = threading.Event(), threading.Event()

        class SlowLLM(FakeLLM):
            def ask(self, messages):
                asked.set()
                answer.wait(10)
                return self.answer

        slow = SlowLLM(plan(LINEAR, KNN))
        with patch.dict(run.STRATEGIES, llm_basic=lambda seed: LLMOnly("basic", slow)), \
                patch.object(web, "QUICK", 0.05):
            web.start("wine_type", "llm_basic")
            old = web.current
            # A second click must not add a step.
            for response in (web.step(), web.step(), web.page(), web.progress(now=True)):
                self.assertIn("Still working", response.body.decode())
            self.assertTrue(asked.wait(10))
            self.assertEqual(web.progress().status_code, 204)
            web.start("wine_type", "classical")
            answer.set()
            old.worker.join()
        # The late answer belongs to the old experiment and must not touch the new one.
        self.assertEqual((web.current.strategy, web.current.experiment.history), ("classical", []))
        self.assertEqual((len(old.experiment.history), old.working), (1, False))
        self.assertNotIn("Still working", old.html)

    def test_unexpected_error_is_shown(self):
        self.start(None)  # the fake LLM breaks its promise to return text
        with self.assertLogs("uvicorn.error"):
            html = click()
        self.assertIn("Unexpected error", html)
        self.assertNotIn("Still working", html)
        self.assertIsNone(web.current.result)

    def test_llm_failure_never_looks_like_a_finish(self):
        self.start("no plan here")
        for _ in range(2):
            html = click(auto=True)
            self.assertIn("Stopped without a score", html)
            self.assertNotIn("auto=true", html)
        self.assertEqual((web.current.result, web.finished), (None, {}))


class ClientTests(unittest.TestCase):
    """The real client against a small local server."""

    def setUp(self):
        test = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                test.path, test.auth = self.path, self.headers["Authorization"]
                test.sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(test.status)
                self.end_headers()
                self.wfile.write(test.reply.encode())

            def log_message(self, *args):
                pass

        self.status, self.reply = 200, '{"choices": [{"message": {"content": "hello"}}]}'
        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        environment = patch.dict(os.environ, LLM_API_KEY="secret", LLM_MODEL="any-model", no_proxy="*",
                                 LLM_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1/")
        environment.start()
        self.addCleanup(environment.stop)

    def error(self):
        with self.assertRaises(StrategyError) as caught:
            LLM().ask([{"role": "user", "content": "hi"}])
        return str(caught.exception)

    def test_environment_chooses_the_api_and_the_model(self):
        messages = [{"role": "user", "content": "hi"}]
        self.assertEqual(LLM().ask(messages), "hello")
        self.assertEqual((self.path, self.auth), ("/v1/chat/completions", "Bearer secret"))
        self.assertEqual(self.sent, {"model": "any-model", "messages": messages})

    def test_api_errors_are_readable_and_hide_the_key(self):
        self.status, self.reply = 401, "wrong key: secret"
        self.assertIn("401: wrong key: ***", self.error())

    def test_strange_replies_and_dead_servers(self):
        for self.reply in ("<html>", "{}", "[]", '{"choices": []}', '{"choices": [{"message": {"content": null}}]}'):
            self.assertIn("LLM", self.error())
        with patch.dict(os.environ, LLM_BASE_URL="http://127.0.0.1:1"):
            self.assertIn("could not be reached", self.error())

    def test_missing_key(self):
        with patch.dict(os.environ, LLM_API_KEY=""):
            self.assertIn("LLM_API_KEY", self.error())


if __name__ == "__main__":
    unittest.main()
