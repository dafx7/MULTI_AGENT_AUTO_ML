"""Demo page: watch one strategy work on one task, step by step.

Start it with:  python -m uvicorn web.app:app
Every button sends a request here, and the answer is a piece of HTML that HTMX puts on the page.
"""
from __future__ import annotations

from pathlib import Path
from threading import Lock

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from framework import Experiment, StrategyError, Task
from framework.strategy import steps
from run import STRATEGIES, log_path

HERE = Path(__file__).resolve().parent
SEED = 0

app = FastAPI()
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


class Demo:
    """The experiment on screen."""

    def __init__(self, task: str, strategy: str):
        self.task, self.strategy = task, strategy
        self.experiment = Experiment(Task.load(task_files()[task]), seed=SEED,
                                     log_path=log_path(task, strategy, SEED))
        self._decider = STRATEGIES[strategy](SEED)
        self._steps = steps(self._decider, self.experiment)
        self.step = None      # the latest step
        self.failed = ""      # why the strategy could not continue, for example an LLM error
        self.stopped = ""     # why the experiment ended
        self.result = None    # filled in at the end, with the test score
        self.observed = self._observe()

    @property
    def plan(self):
        return self._decider.plan

    def _observe(self) -> dict:
        return {"runs_left": self.experiment.runs_left, "best": self.experiment.best(),
                "error": self.step.error if self.step else None}

    def advance(self):
        if self.result or self.failed:
            return
        self.observed = self._observe()  # what the strategy sees before it decides
        try:
            self.step = next(self._steps, None)
        except StrategyError as problem:
            self.failed = str(problem)
            return
        if self.step and self.step.decision.action == "train":
            return
        if self.step:
            self.stopped = self.step.decision.reason
        elif self.experiment.runs_left == 0:
            self.stopped = "The budget is used up"
        else:
            self.stopped = "Too many rejected configurations"
        self.result = self.experiment.finish()


# shortcut: one experiment in memory, shared by every browser tab; add sessions if several people use it at once
current: Demo | None = None
finished: dict[tuple[str, str], Demo] = {}
lock = Lock()


def task_files() -> dict[str, Path]:
    return {path.stem: path for path in sorted((HERE.parent / "tasks").glob("*.json"))}


def render(template: str, auto: bool = False) -> HTMLResponse:
    same_task = [demo for demo in finished.values() if current and demo.task == current.task]
    return HTMLResponse(templates.get_template(template).render(
        demo=current, finished=same_task, auto=auto, tasks=task_files(), strategies=STRATEGIES))


@app.get("/")
def page():
    with lock:
        return render("page.html")


@app.post("/start")
def start(task: str = Form(), strategy: str = Form()):
    global current
    if task not in task_files() or strategy not in STRATEGIES:
        raise HTTPException(404, "Unknown task or strategy")
    with lock:
        current = Demo(task, strategy)
        return render("experiment.html")


@app.post("/step")
def step(auto: bool = False):
    """One step. With auto, the returned HTML asks for the next step by itself."""
    with lock:
        if current is None:
            raise HTTPException(409, "Start an experiment first")
        current.advance()
        if current.result:
            finished[current.task, current.strategy] = current
        return render("experiment.html", auto)
