"""Demo page: watch one strategy work on one task, step by step.

Start it with:  python -m uvicorn web.app:app
Every button sends a request here, and the answer is a piece of HTML that HTMX puts on the page.
"""
from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock, Thread

from fastapi import FastAPI, Form, HTTPException, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from framework import Experiment, StrategyError, Task
from framework.strategy import steps
from run import STRATEGIES, log_path

HERE = Path(__file__).resolve().parent
SEED = 0
QUICK = 1  # seconds; a slower step shows "Still working" and the page keeps asking for the result

app = FastAPI()
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
templates = Jinja2Templates(directory=HERE / "templates")


class Demo:
    """The experiment on screen."""

    def __init__(self, task: str, strategy: str):
        self.task, self.strategy = task, strategy
        self.experiment = Experiment(Task.load(task_files()[task]), seed=SEED,
                                     log_path=log_path(task, strategy, SEED))
        self.lock = Lock()    # one step at a time; a new experiment never waits for an old one
        self.html = ""        # what the page shows, so a reload does not wait for a slow step
        self.worker = None    # the thread that runs the latest step
        self.working = False  # that step is still running
        self.auto = False     # "Run to end" was pressed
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


def task_files() -> dict[str, Path]:
    return {path.stem: path for path in sorted((HERE.parent / "tasks").glob("*.json"))}


def draw(demo: Demo):
    same_task = [other for other in list(finished.values()) if other.task == demo.task]
    demo.html = templates.get_template("experiment.html").render(demo=demo, finished=same_task)


def work(demo: Demo):
    """One step, in the background: a browser may drop a connection that waits a minute for an LLM."""
    try:
        demo.advance()
    except Exception as problem:  # nobody else would see an error in a background thread
        logging.getLogger("uvicorn.error").exception("The step failed")
        demo.failed = f"Unexpected error, see the terminal: {problem}"
    with demo.lock:
        if demo.result:
            finished[demo.task, demo.strategy] = demo
        demo.working = False
        draw(demo)


@app.get("/")
def page():
    return HTMLResponse(templates.get_template("page.html").render(
        demo=current, tasks=task_files(), strategies=STRATEGIES))


@app.post("/start")
def start(task: str = Form(), strategy: str = Form()):
    global current
    if task not in task_files() or strategy not in STRATEGIES:
        raise HTTPException(404, "Unknown task or strategy")
    demo = Demo(task, strategy)
    draw(demo)
    current = demo
    return HTMLResponse(demo.html)


@app.post("/step")
def step(auto: bool = False):
    """Start one step. With auto, the returned HTML asks for the next step by itself."""
    demo = current  # stays the same during a slow step, even if someone starts a new experiment
    if demo is None:
        raise HTTPException(409, "Start an experiment first")
    with demo.lock:
        if not (demo.working or demo.result or demo.failed):
            demo.working, demo.auto = True, auto
            draw(demo)
            demo.worker = Thread(target=work, args=(demo,), daemon=True)
            demo.worker.start()
    demo.worker.join(QUICK)
    return HTMLResponse(demo.html)


@app.get("/progress")
def progress(now: bool = False):
    """The page asks this every second during a slow step. 204 tells HTMX to change nothing yet.
    After a broken connection it asks with now, to get the current view even if the step is still running."""
    demo = current
    if demo is None:
        raise HTTPException(409, "Start an experiment first")
    return Response(status_code=204) if demo.working and not now else HTMLResponse(demo.html)
