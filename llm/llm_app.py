"""Version B: LLM-only. One prompt in, one answer out.

The LLM writes a plan with every configuration at once. It uses no tools, never touches the
environment and never sees a score. The framework trains the plan afterwards.

Print a plan without training anything:  python llm/llm_app.py tasks/wine_type.json --prompt basic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from framework import Decision, Experiment, Strategy, StrategyError, Task  # noqa: E402
from llm.client import LLM  # noqa: E402

BASIC = """You choose machine learning experiments. This is the task:

{facts}

"models" lists every allowed model with the legal values of its settings. The values of each numeric
setting are ordered from the simplest to the most complex model.

Write a plan of exactly {budget} different configurations. Each one is trained once with
cross-validation, and the best one that meets the constraints counts. You get one answer: you will not
see any scores and cannot change the plan later. Illegal or repeated configurations are lost.
"""

ADVICE = """
Advice for a good plan:
- Study the data summary first. Few rows favour simple models, and a small smallest_class_share
  often calls for balanced class weights.
- If there are constraints, choose configurations that are likely to meet them.
- Start with safe, medium settings for several models. Then vary the models most likely to do well.
- Spread your choices. You cannot see scores, so do not bet everything on one model.
"""

FORMAT = """
Answer with JSON only, in this form, and give a value for every setting of the chosen model:
{"plan": [{"model": "...", "params": {"...": ...}, "reason": "one short sentence"}]}
"""

PROMPTS = {"basic": BASIC + FORMAT, "guided": BASIC + ADVICE + FORMAT}


def write_prompt(kind: str, briefing: dict) -> str:
    facts = "\n".join(f"{name}: {json.dumps(value)}" for name, value in briefing.items())
    return PROMPTS[kind].replace("{budget}", str(briefing["budget"])).replace("{facts}", facts)


def read_plan(answer: str, budget: int) -> list[Decision]:
    """Turn the LLM's answer into decisions. Illegal configurations stay in: the framework rejects them."""
    text = answer.split("</think>")[-1]  # some models show their thinking first
    try:
        items = json.loads(text[text.index("{"):text.rindex("}") + 1])["plan"]
    except (ValueError, KeyError) as error:
        raise StrategyError("The LLM's answer is not a readable plan") from error
    if not isinstance(items, list) or not items:
        raise StrategyError("The LLM's answer has no list of configurations")
    plan = []
    for item in items[:budget]:
        reason = "No reason given"
        if isinstance(item, dict):
            reason = str(item.pop("reason", reason))
        plan.append(Decision("train", item, reason))
    return plan


class LLMOnly(Strategy):
    def __init__(self, prompt: str, llm=None):
        self.name = f"llm_{prompt}"
        self._prompt, self._llm = prompt, llm or LLM()

    def write_plan(self, briefing) -> list[Decision]:
        """The only LLM call."""
        messages = [{"role": "user", "content": write_prompt(self._prompt, briefing)}]
        answer = self._llm.ask(messages)
        self.log("llm", model=self._llm.model, messages=messages, answer=answer)
        return read_plan(answer, briefing["budget"])

    def decide(self, briefing, history, last_error):
        """Hand over the plan one by one. History and errors are ignored on purpose."""
        if self.plan is None:
            self.plan = self.write_plan(briefing)
            self._remaining = iter(self.plan)
        return next(self._remaining, Decision("finish", reason="The plan is finished"))


def main():
    parser = argparse.ArgumentParser(description="Ask the LLM for a plan. Nothing is trained.")
    parser.add_argument("task", help="path to a task file, e.g. tasks/wine_type.json")
    parser.add_argument("--prompt", choices=PROMPTS, default="basic")
    args = parser.parse_args()
    briefing = Experiment(Task.load(args.task)).briefing()
    try:
        plan = LLMOnly(args.prompt).write_plan(briefing)
    except StrategyError as problem:
        raise SystemExit(f"No plan: {problem}")
    for number, item in enumerate(plan, 1):
        print(f"{number:>2}. {json.dumps(item.config)}\n    why: {item.reason}")


if __name__ == "__main__":
    main()
