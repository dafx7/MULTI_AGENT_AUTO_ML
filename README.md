# Multi-Agent AutoML

A task-agnostic framework for comparing three ways of choosing machine learning experiments: a rule-based
agent, an LLM-only system, and an agentic AI. Describe an ML problem in one JSON file, and every version
runs on it under the same data split and training budget.

New here, or an AI agent picking this up? Read [AGENTS.md](AGENTS.md) for the full context.

## Run it

Python 3.10 or newer. Only the LLM versions need an API key.

```
pip install -r requirements.txt
python run.py tasks/student_risk.json --strategy classical
python run.py tasks/diabetes_progression.json --strategy random --seed 1
python -m unittest discover tests
```

Each experiment prints its decisions and writes a full log to a new file in `runs/`.

## Use an LLM

Copy `example.env` to `.env`, put your API key in it, and load it in every new terminal. `.env` is ignored by
Git; never commit a key.

```
cp example.env .env
set -a; source .env; set +a
```

On Windows PowerShell, use `$env:LLM_API_KEY = "your-key"` instead. Then:

```
python llm/llm_app.py tasks/wine_type.json --prompt basic
python run.py tasks/wine_type.json --strategy llm_guided
```

The first command only prints the LLM's plan. The second also trains it. Any API that follows the OpenAI chat
format works: change `LLM_BASE_URL` and `LLM_MODEL`. Never compare results that came from different models.

## Show it in a browser

```
python -m uvicorn web.app:app
```

Open http://localhost:8000, pick a task and a strategy, then press **Next step** to go through one decision at
a time or **Run to end** to let it continue by itself. Only the LLM strategies need internet.

## The implementations

| Version | Where | Status |
| --- | --- | --- |
| A. Classical agent: fixed rules, no LLM | `agent/agent.py` | Working |
| B. LLM-only: plans every run upfront, never sees a score | `llm/llm_app.py` | Working, with two prompts |
| C. Agentic AI: reads each score, then decides the next run | `agentic_ai/agentic_app.py` | Not built yet |
| Baseline: random search | `framework/strategy.py` | Working |

Libraries: NumPy, pandas, scikit-learn, FastAPI, HTMX. Data credits are in [data/README.md](data/README.md).

The demo page's look is adapted from
[Dashboard for Personal Finance Management](https://dribbble.com/shots/26389106-Dashboard-for-Personal-Finance-Management)
by Outcrowd. Its font is [Inter](https://rsms.me/inter/), under the license in `web/static/inter-LICENSE.txt`.
