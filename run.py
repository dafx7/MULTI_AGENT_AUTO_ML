"""Run one strategy on one task:  python run.py tasks/student_risk.json --strategy classical"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from agent.agent import ClassicalAgent
from framework import Experiment, StrategyError, Task, run_strategy
from framework.strategy import RandomSearch
from llm.llm_app import LLMOnly

# Add the agentic version here once it exists.
STRATEGIES = {
    "classical": lambda seed: ClassicalAgent(),
    "llm_basic": lambda seed: LLMOnly("basic"),
    "llm_guided": lambda seed: LLMOnly("guided"),
    "random": lambda seed: RandomSearch(seed),
}
RUNS = Path(__file__).resolve().parent / "runs"


def log_path(task: str, strategy: str, seed: int) -> Path:
    """A new file every time: LLM answers differ, so an old log cannot be recreated."""
    return RUNS / f"{task}-{strategy}-seed{seed}-{datetime.now():%Y%m%d-%H%M%S}.jsonl"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one strategy on one ML task.")
    parser.add_argument("task", help="path to a task file, e.g. tasks/student_risk.json")
    parser.add_argument("--strategy", choices=STRATEGIES, default="classical")
    parser.add_argument("--seed", type=int, default=0, help="changes the data split and the folds")
    args = parser.parse_args(argv)

    task = Task.load(args.task)
    log = log_path(task.name, args.strategy, args.seed)
    experiment = Experiment(task, seed=args.seed, log_path=log)
    print(f"{task.name}: {task.description}\nData: {experiment.profile}\n")
    try:
        result = run_strategy(STRATEGIES[args.strategy](args.seed), experiment, verbose=True)
    except StrategyError as problem:
        raise SystemExit(f"Stopped without a score: {problem}\nLog: {log}")
    print(f"\nBest run: {result['best_run']} of {result['runs_used']}  {result['config']}")
    print(f"Rejected configurations: {result['rejected']}")
    if result["test"]:
        print(f"Validation: {result['validation']}\nHeld-out test: {result['test']}")
        if task.constraints:
            print(f"Constraints met in validation: {result['meets_constraints']}")
    print(f"Log: {log}")
    return result


if __name__ == "__main__":
    main()
