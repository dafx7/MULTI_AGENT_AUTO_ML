"""Run one strategy on one task:  python run.py tasks/student_risk.json --strategy classical"""
from __future__ import annotations

import argparse
from pathlib import Path

from agent.agent import ClassicalAgent
from framework import Experiment, Task, run_strategy
from framework.strategy import RandomSearch

# Add the LLM-only and agentic versions here once they exist.
STRATEGIES = {"classical": lambda seed: ClassicalAgent(), "random": lambda seed: RandomSearch(seed)}
ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one strategy on one ML task.")
    parser.add_argument("task", help="path to a task file, e.g. tasks/student_risk.json")
    parser.add_argument("--strategy", choices=STRATEGIES, default="classical")
    parser.add_argument("--seed", type=int, default=0, help="changes the data split and the folds")
    args = parser.parse_args(argv)

    task = Task.load(args.task)
    log = ROOT / "runs" / f"{task.name}-{args.strategy}-seed{args.seed}.jsonl"
    experiment = Experiment(task, seed=args.seed, log_path=log)
    print(f"{task.name}: {task.description}\nData: {experiment.profile}\n")
    result = run_strategy(STRATEGIES[args.strategy](args.seed), experiment, verbose=True)
    print(f"\nBest run: {result['best_run']} of {result['runs_used']}  {result['config']}")
    print(f"Validation: {result['validation']}\nHeld-out test: {result['test']}")
    if task.constraints:
        print(f"Constraints met in validation: {result['meets_constraints']}")
    print(f"Log: {log}")
    return result


if __name__ == "__main__":
    main()
