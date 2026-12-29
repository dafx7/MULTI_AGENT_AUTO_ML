"""The strategy interface and the loop: observe, decide, act, repeat."""
from __future__ import annotations

import random
from dataclasses import dataclass

from . import space
from .experiment import Experiment


@dataclass
class Decision:
    action: str               # "train" or "finish"
    config: dict | None = None
    reason: str = ""


class StrategyError(RuntimeError):
    """A strategy cannot continue, for example because its LLM is unreachable. There is no score then."""


class Strategy:
    """Every version (classical, LLM-only, agentic) implements this one method.

    A strategy only sees what it is handed: the briefing, the past runs, and the last
    error. It never touches the data or the test set.
    """
    name = "strategy"
    plan: list[Decision] | None = None  # only for strategies that decide everything upfront

    def log(self, event: str, **fields):
        """Write to the experiment's log. Does nothing outside an experiment."""

    def decide(self, briefing: dict, history: list[dict], last_error: str | None) -> Decision:
        raise NotImplementedError


class RandomSearch(Strategy):
    """Baseline: picks legal configurations at random and ignores all feedback."""
    name = "random"

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    def decide(self, briefing, history, last_error):
        model = self._rng.choice(sorted(briefing["models"]))
        params = {k: self._rng.choice(v) for k, v in briefing["models"][model].items()}
        return Decision("train", {"model": model, "params": params}, "random pick")


@dataclass
class Step:
    """One turn of the loop: what was decided, and the run or the error it led to."""
    decision: Decision
    record: dict | None = None
    error: str | None = None


def steps(strategy: Strategy, experiment: Experiment, max_rejected: int = 20):
    """The loop, one Step at a time. The caller calls experiment.finish() when it ends."""
    briefing, error = experiment.briefing(), None
    strategy.log = experiment.log
    while experiment.runs_left > 0 and experiment.rejected < max_rejected:
        try:
            decision = strategy.decide(briefing, [dict(r) for r in experiment.history], error)  # observe + decide
        except StrategyError as problem:
            experiment.log("failed", error=str(problem))
            raise
        if decision.action == "finish":
            yield Step(decision)
            return
        if decision.action != "train":
            raise ValueError(f"Unknown action '{decision.action}'")
        try:
            record, error = experiment.train(decision.config, decision.reason), None        # act
        except ValueError as problem:
            record, error = None, str(problem)
        yield Step(decision, record, error)


def run_strategy(strategy: Strategy, experiment: Experiment, max_rejected: int = 20, verbose=False) -> dict:
    for step in steps(strategy, experiment, max_rejected):
        if verbose and step.record:
            print(f"  run {step.record['run']:>2}  {step.record['validation']}  {step.record['config']}\n"
                  f"          why: {step.decision.reason}")
    return experiment.finish()
