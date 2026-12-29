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


class Strategy:
    """Every version (classical, LLM-only, agentic) implements this one method.

    A strategy only sees what it is handed: the briefing, the past runs, and the last
    error. It never touches the data or the test set.
    """
    name = "strategy"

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


def run_strategy(strategy: Strategy, experiment: Experiment, max_rejected: int = 20, verbose=False) -> dict:
    briefing, error = experiment.briefing(), None
    while experiment.runs_left > 0 and experiment.rejected < max_rejected:
        decision = strategy.decide(briefing, [dict(r) for r in experiment.history], error)  # observe + decide
        if decision.action == "finish":
            break
        if decision.action != "train":
            raise ValueError(f"Unknown action '{decision.action}'")
        try:
            record, error = experiment.train(decision.config, decision.reason), None        # act
        except ValueError as problem:
            error = str(problem)
            continue
        if verbose:
            print(f"  run {record['run']:>2}  {record['validation']}  {record['config']}\n"
                  f"          why: {decision.reason}")
    return experiment.finish()
