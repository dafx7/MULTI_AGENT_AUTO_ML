# Multi-Agent AutoML

A task-agnostic framework for comparing three ways of choosing machine learning experiments: a rule-based
agent, an LLM-only system, and an agentic AI. Describe an ML problem in one JSON file, and every version
runs on it under the same data split and training budget.

New here, or an AI agent picking this up? Read [AGENTS.md](AGENTS.md) for the full context.

## Run it

Python 3.10 or newer. No API key is needed yet.

```
pip install -r requirements.txt
python run.py tasks/student_risk.json --strategy classical
python run.py tasks/diabetes_progression.json --strategy random --seed 1
python -m unittest discover tests
```

Each run prints its decisions and writes a full log to `runs/`.

## Show it in a browser

```
python -m uvicorn web.app:app
```

Open http://localhost:8000, pick a task and a strategy, then press **Next step** to go through one decision at
a time or **Run to end** to let it continue by itself. It works without internet.

## The implementations

| Version | Where | Status |
| --- | --- | --- |
| A. Classical agent: fixed rules, no LLM | `agent/agent.py` | Working |
| B. LLM-only: plans every run upfront, never sees a score | `llm/llm_app.py` | Not built yet |
| C. Agentic AI: reads each score, then decides the next run | `agentic_ai/agentic_app.py` | Not built yet |
| Baseline: random search | `framework/strategy.py` | Working |

Libraries: NumPy, pandas, scikit-learn, FastAPI, HTMX. Data credits are in [data/README.md](data/README.md).

The demo page's look is adapted from
[Dashboard for Personal Finance Management](https://dribbble.com/shots/26389106-Dashboard-for-Personal-Finance-Management)
by Outcrowd. Its font is [Inter](https://rsms.me/inter/), under the license in `web/static/inter-LICENSE.txt`.
