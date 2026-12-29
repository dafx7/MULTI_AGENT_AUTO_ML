"""Task-agnostic ML experiment framework.

A task file describes the ML problem. A strategy chooses experiments.
The Experiment runs them, enforces the budget and keeps the log.
"""
from .task import Task
from .experiment import Experiment, BudgetError
from .strategy import Decision, Strategy, StrategyError, run_strategy

__all__ = ["Task", "Experiment", "BudgetError", "Decision", "Strategy", "StrategyError", "run_strategy"]
