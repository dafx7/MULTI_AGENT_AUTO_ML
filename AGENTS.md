# Project overview

Context for anyone, human or AI agent, who joins this project without having seen earlier discussions.
Update the Status and Open decisions sections whenever they change.

## What this is

A group assignment for a university course, *Multiagent Systems & Agentic AI*. The assignment: solve ONE
problem in THREE ways and explain what changes between them.

- **A. Classical agent**: rules, no LLM. Needs a goal, an environment, at least 3 rules and 2 actions.
- **B. LLM-only**: prompt in, answer out. No tools, no loop. Needs at least 2 prompt variations.
- **C. Agentic AI**: an LLM in an observe, decide, act loop. Needs at least 1 tool and 2 possible actions.

Our problem is **choosing machine learning experiments**: given a dataset, a metric and a limited number of
training runs, find the best model. The lecturer has approved this theme.

We want the contribution to be the **framework**, not a result on one dataset. A new ML problem should need
only a new task file. Student failure prediction is just one example task.

Deliverables: source code, a 5-8 minute video in which every member takes part, and a 3-5 page report. The
report needs a comparison table and answers to seven questions about agents, LLMs, tools and failures. Every
member must be able to explain all the code, so **simple and readable beats clever**.

## How it works

```
task file (JSON) -> Experiment (the environment) <-> Strategy (A, B, C or random)
                                                      observe -> decide -> act
```

| Path | Role |
| --- | --- |
| `tasks/*.json` | One file per ML problem: data, target, metric, constraints, allowed models, budget |
| `framework/task.py` | Loads and validates a task file; lists the metrics |
| `framework/data.py` | Loads and splits data, preprocesses it, builds the summary that strategies see |
| `framework/space.py` | The models and settings that every strategy may choose from |
| `framework/experiment.py` | Trains, scores, enforces the budget, logs, ranks runs |
| `framework/strategy.py` | The `Strategy` interface, the main loop, and the random baseline |
| `agent/agent.py` | Version A: six rules |
| `llm/client.py` | The LLM client that B and C share; environment variables choose the API and model |
| `llm/llm_app.py` | Version B: one LLM call writes the whole plan, with a `basic` or `guided` prompt |
| `run.py` | Command line entry point; new strategies are registered here |
|`web/`|The demo page (FastAPI and HTMX): one strategy on one task, step by step|
| `tests/` | `python -m unittest discover tests` |

To add a strategy, subclass `Strategy` and implement `decide(briefing, history, last_error)`. Return
`Decision("train", config, reason)` or `Decision("finish")`, then register it in `run.py`. A config looks like
`{"model": "random_forest", "params": {"max_depth": 8}}`; missing settings get defaults. If the strategy cannot
continue, raise `StrategyError`: the experiment then stops without a score. Never fall back to another strategy.

## Rules that keep the comparison fair

1. Every version uses the same task file, seed, search space and run budget.
2. Strategies see only the briefing, past runs and their last error. Never give them the data or test set.
3. The best run is chosen by cross-validation. The test set is scored once, in `finish()`.
4. Illegal or repeated configurations are rejected and counted, but cost no training run. B still loses them: it
   gets no second LLM call and no spare configurations, because it may not react to its environment.
5. No rule or prompt may mention a specific dataset. Problem details belong in the task file.
6. B and C must use the same LLM. API keys go in environment variables, never in the repo, which is public.

## Status

Working: the framework, the classical agent, version B, random search, four sample tasks (two classification
tasks on the student data, one three-class task, one regression task), the web demo page, and the tests. The
tests use a fake LLM; the `basic` prompt has also returned a valid plan from the real one.

Not built: `agentic_ai/agentic_app.py` (C), the feedback audit, the script that builds the comparison table, the
report and the video. The web page picks up new strategies from `run.py`. Replaying a
saved experiment there is planned together with version C, in case the LLM is unreachable during a demo.

Fix before C: a legal configuration that fails during training (for example metric `f1` on a three-class task)
is not counted as rejected, so a strategy that keeps repeating it would never stop.

Known issue: across 3 seeds per task, the classical agent and random search score close together. The sample
tasks may be too easy, or the budget of 10 too generous, for strategies to stand apart. Harder tasks or
smaller budgets are needed before drawing conclusions.

## Proposed novelty (not yet confirmed by the group)

**Feedback audit.** An LLM agent may look agentic while only repeating what it already knows about ML. Run
version C three ways: with real scores, with no scores, and with scores shuffled between past runs. Real minus
shuffled is the *feedback gain*, the part the loop itself contributes.

**Feedback gate (stretch goal).** Before each run, ask the LLM twice, with real and with shuffled scores. If its
choices keep matching, let the classical agent choose the next run.

Shuffled feedback is an existing technique, used in biology (PermuLoop, NeurIPS 2026 workshop) and physics
("Prior or Feedback?", arXiv 2610.12325). LLM tuning agents also exist (AutoML-Agent, arXiv 2410.02958). In a
short search we found no reusable tabular AutoML framework that combines them. Do not claim to be "the first".

## Open decisions

- Confirm the feedback audit as the novelty.
- Who supplies the LLM key for the final results. B and C use `deepseek-v4.1-flash` on OpenCode Go by default.
- Deadline and group size (4 or 5).

## Next steps

1. Version C, using the client in `llm/client.py`.
2. The feedback audit: change what `history` shows the agent, not the agent itself.
3. Harder tasks, every version on seeds 0 to 4, and the comparison table with averages and spread.

## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues on `dafx7/MULTI_AGENT_AUTO_ML`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
