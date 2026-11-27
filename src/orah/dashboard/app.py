"""Dashboard server: hosts one run engine at a time and relays it to the page over SSE.

The browser talks only to this server. The server talks to orahd itself, as the operator
client "dashboard" (not an agent client, so its Resume is accepted; orahd refuses any request
carrying an Origin header, R25). Like orahd, this server refuses foreign `Host` headers while
bound to loopback; on top of that it refuses requests whose `Origin` is not its own page.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orah import paths
from orah.agent.engine import ENDED_BY_OPERATOR, JUDGE_MODES, Event, RunRefused
from orah.agent.tasks import resolve_task
from orah.config import OrahConfig
from orah.daemon.app import _LOOPBACK_HOSTS, _host_name, _is_loopback

STATIC = Path(__file__).parent / "static"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
_RUN_ID = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
END_JOIN_S = 30.0  # how long shutdown waits for the engine thread before stopping the arm

EngineFactory = Callable[["DashboardGate", Callable[[Event], None], str], Any]


class DashboardGate:
    """`Gate` answered from the page: each wait blocks until the matching POST arrives.

    `end()` makes the active wait, and every later one, return its "end" answer at once.
    """

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._waiting: str | None = None  # "acceptance" | "judge" | "operator"
        self._answer: Any = None
        self._ended = False

    @property
    def waiting(self) -> str | None:
        return self._waiting

    def _wait(self, kind: str) -> Any:
        with self._cv:
            if self._ended:
                return None
            self._waiting, self._answer = kind, None
            self._cv.notify_all()
            while self._answer is None and not self._ended:
                self._cv.wait()
            answer = None if self._ended and self._answer is None else self._answer
            self._waiting, self._answer = None, None
            self._cv.notify_all()
            return answer

    def wait_acceptance(self, plan: str) -> tuple[str, str | None]:
        answer = self._wait("acceptance")
        return ("end", None) if answer is None else answer

    def judge(self, task: str, attempt: int) -> dict:
        answer = self._wait("judge")
        if answer is None:
            return {"solved": None, "note": ENDED_BY_OPERATOR, "judge": "human"}
        return answer

    def wait_operator(self, reason: str) -> str:
        return "end" if self._wait("operator") is None else "continue"

    def answer(self, kind: str, value: Any, timeout: float) -> bool:
        """Deliver `value` to a wait of `kind`. A click may land just before the engine starts
        waiting, so wait up to `timeout` for it; never store an answer for later."""
        with self._cv:
            ready = self._cv.wait_for(
                lambda: self._ended or (self._waiting == kind and self._answer is None), timeout)
            if not ready or self._ended:
                return False
            self._answer = value
            self._cv.notify_all()
            return True

    def end(self) -> None:
        with self._cv:
            self._ended = True
            self._cv.notify_all()


class RunBody(BaseModel):
    task: str
    judge: str = "human"


class RejectBody(BaseModel):
    note: str = ""


class VerdictBody(BaseModel):
    solved: bool | None
    note: str = ""


def _daemon_url(cfg: OrahConfig) -> str:
    host = cfg.daemon.host if cfg.daemon.host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    return f"http://{host}:{cfg.daemon.port}"


class _Desk:
    """The live run: its engine thread, gate and event log (replayed to every new stream)."""

    def __init__(self, factory: EngineFactory, operator: Any, answer_wait_s: float):
        self.factory = factory
        self.operator = operator
        self.answer_wait_s = answer_wait_s
        self.lock = threading.Lock()
        self.gen = 0  # bumps on every new run; streams then reset and replay
        self.seq = 0
        self.events: list[dict] = []
        self.thread: threading.Thread | None = None
        self.engine: Any = None
        self.gate = DashboardGate()
        self.info: dict = {"running": False, "ending": False, "task": None, "judge": None,
                           "run_id": None, "phase": "idle"}
        self.closing = False

    # ---- events --------------------------------------------------------------------------

    def _append(self, t: float, phase: str, kind: str, data: dict) -> None:
        with self.lock:
            self.seq += 1
            if kind == "phase":
                self.info["phase"] = data.get("phase", phase)
            run_id = getattr(self.engine, "run_id", None)
            if run_id:
                self.info["run_id"] = run_id
            self.events.append({"seq": self.seq, "t": t, "phase": phase, "kind": kind,
                                "run_id": self.info["run_id"], "data": data})

    def on_event(self, ev: Event) -> None:
        self._append(ev.t, ev.phase, ev.kind, ev.data)

    def local(self, kind: str, data: dict) -> None:
        self._append(time.time(), self.info["phase"], kind, data)

    # ---- run -----------------------------------------------------------------------------

    def start(self, task: str, judge: str) -> None:
        with self.lock:
            if self.info["running"]:
                raise HTTPException(409, "a run is already in progress; end it first")
            self.gen += 1
            self.events = []
            self.engine = None
            self.gate = DashboardGate()
            self.info = {"running": True, "ending": False, "task": task, "judge": judge,
                         "run_id": None, "phase": "starting"}
            gate = self.gate
        self.local("run", {"task": task, "judge": judge})
        self.thread = threading.Thread(target=self._work, args=(task, judge, gate),
                                       name="orah-dashboard-run", daemon=True)
        self.thread.start()

    def _work(self, task: str, judge: str, gate: DashboardGate) -> None:
        engine = None
        try:
            engine = self.factory(gate, self.on_event, judge)
            with self.lock:
                self.engine = engine
                ending = self.info["ending"]
            if ending:  # End pressed while the engine was being built
                engine.cancel()
            engine.run(task)
        except RunRefused as exc:
            self.local("error", {"message": str(exc)})
        except Exception as exc:  # noqa: BLE001 - shown on the page; the server keeps serving
            self.local("error", {"message": f"run failed: {type(exc).__name__}: {exc}"})
        finally:
            close = getattr(engine, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:  # noqa: BLE001
                    self.local("error", {"message": f"cleanup failed: {exc}"})
            with self.lock:
                self.info["running"] = False
                self.info["ending"] = False
            self.local("closed", {})

    def end(self) -> None:
        with self.lock:
            if not self.info["running"]:
                raise HTTPException(409, "no run in progress")
            self.info["ending"] = True
            engine = self.engine
        self.gate.end()
        if engine is not None:
            engine.cancel()
        self.local("ending", {})

    def answer(self, kind: str, value: Any) -> None:
        if not self.gate.answer(kind, value, self.answer_wait_s):
            raise HTTPException(409, f"the run is not waiting for {kind}")

    def shutdown(self) -> None:
        """Server exit: end the run, give the engine time to clean up, else stop the arm."""
        self.closing = True
        thread = self.thread
        if thread is None or not thread.is_alive():
            return
        try:
            self.end()
        except HTTPException:
            pass
        thread.join(END_JOIN_S)
        if thread.is_alive():  # a model call that does not return: at least halt the arm
            try:
                self.operator.stop()
            except Exception as exc:  # noqa: BLE001
                print(f"orah dashboard: could not stop the arm on exit: {exc}", flush=True)

    # ---- stream --------------------------------------------------------------------------

    async def stream(self, request: Request):
        gen, idx, last = None, 0, time.monotonic()
        yield "retry: 2000\n\n"
        while not self.closing:
            with self.lock:
                if self.gen != gen:
                    gen, idx, new, reset = self.gen, 0, [], True
                else:
                    new, reset = self.events[idx:], False
            if reset:
                yield "event: reset\ndata: {}\n\n"
                continue
            for ev in new:
                yield f"id: {ev['seq']}\ndata: {json.dumps(ev, default=str)}\n\n"
            idx += len(new)
            if new:
                last = time.monotonic()
                continue
            if await request.is_disconnected():
                break
            if time.monotonic() - last > 15:
                last = time.monotonic()
                yield ": ping\n\n"
            await asyncio.sleep(0.1)


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def read_history(runs_dir: Path, task: str | None = None) -> list[dict]:
    """Engine runs (those whose meta.json has verdict.timing), oldest first."""
    rows = []
    for meta_path in runs_dir.glob("*/meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        verdict = meta.get("verdict") if isinstance(meta, dict) else None
        timing = verdict.get("timing") if isinstance(verdict, dict) else None
        if not isinstance(timing, dict):
            continue
        if task is not None and meta.get("task") != task:
            continue
        attempts = [{"inference_s": _num(a.get("inference_s")), "solved": a.get("solved")}
                    for a in timing.get("attempts") or [] if isinstance(a, dict)]
        rows.append({
            "run_id": meta.get("run_id", meta_path.parent.name),
            "task": meta.get("task"),
            "agent": meta.get("agent"),
            "start": meta.get("started"),
            "explore_s": _num(timing.get("explore_s")),
            "first_request_s": _num(timing.get("first_request_s")),
            "attempts": attempts,
            "solved": verdict.get("solved"),
        })
    rows.sort(key=lambda r: (str(r["start"] or ""), str(r["run_id"])))
    return rows


def _frame_path(runs_dir: Path, run: str, file: str) -> Path | None:
    if not _RUN_ID.match(run):
        return None
    root = runs_dir.resolve()
    run_dir = (root / run).resolve()
    if run_dir.parent != root:
        return None
    try:
        target = (run_dir / file).resolve()
    except (OSError, ValueError):
        return None
    if not target.is_relative_to(run_dir) or target.suffix.lower() not in IMAGE_TYPES:
        return None
    return target if target.is_file() else None


def create_dashboard(
    cfg: OrahConfig,
    engine_factory: EngineFactory,
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    operator: Any = None,
    runs_dir: Path | None = None,
    answer_wait_s: float = 2.0,
) -> FastAPI:
    """The dashboard app. `engine_factory(gate, on_event, judge)` builds a fresh engine for
    each run (with `run(task)`, `cancel()`, `run_id`, and optionally `close()` called after
    the run to release per-run resources such as the code session)."""
    if operator is None:
        from orah.sdk import Robot

        operator = Robot(_daemon_url(cfg), client="dashboard",
                         heartbeat_timeout_s=cfg.daemon.heartbeat_timeout_s)
    runs = Path(runs_dir) if runs_dir is not None else paths.runs_dir()
    desk = _Desk(engine_factory, operator, answer_wait_s)
    check_host = _is_loopback(host)
    origins = {f"http://{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}
    if not check_host:
        origins.add(f"http://{host}:{port}")

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await asyncio.to_thread(desk.shutdown)

    app = FastAPI(title="orah dashboard", lifespan=lifespan)
    app.state.desk = desk

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin is not None and origin not in origins:
            return JSONResponse({"detail": f"refused: Origin {origin!r} is not this dashboard"},
                                status_code=403)
        if check_host:
            name = _host_name(request.headers.get("host", ""))
            if name not in _LOOPBACK_HOSTS:
                return JSONResponse(
                    {"detail": f"refused: Host {name!r} is not localhost, 127.0.0.1 or [::1]"},
                    status_code=403)
        return await call_next(request)

    def call_operator(action: str) -> None:
        try:
            getattr(operator, action)()
        except Exception as exc:  # noqa: BLE001 - orahd down or refused: tell the page
            raise HTTPException(502, f"orahd {action} failed: {exc}") from None

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.post("/api/runs")
    def start_run(body: RunBody) -> dict:
        try:
            task = resolve_task(body.task)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if body.judge not in JUDGE_MODES:
            raise HTTPException(400, f"judge must be one of {', '.join(JUDGE_MODES)}")
        if desk.info["running"]:
            raise HTTPException(409, "a run is already in progress; end it first")
        try:
            st = operator.state()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"orahd is not reachable: {exc}") from None
        if st.get("stop_latched"):
            raise HTTPException(409, f"the arm is stopped (by {st.get('latched_by') or 'unknown'})"
                                     "; press Resume, then start the run")
        desk.start(task, body.judge)
        return {"task": task, "judge": body.judge}

    @app.get("/api/events")
    def events(request: Request) -> StreamingResponse:
        return StreamingResponse(desk.stream(request), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/accept")
    def accept() -> dict:
        desk.answer("acceptance", ("accept", None))
        return {"ok": True}

    @app.post("/api/reject")
    def reject(body: RejectBody) -> dict:
        desk.answer("acceptance", ("reject", body.note.strip() or "rejected by the operator"))
        return {"ok": True}

    @app.post("/api/verdict")
    def verdict(body: VerdictBody) -> dict:
        desk.answer("judge", {"solved": body.solved, "note": body.note.strip(), "judge": "human"})
        return {"ok": True}

    @app.post("/api/end")
    def end() -> dict:
        desk.end()
        return {"ending": True}

    @app.post("/api/stop")
    def stop() -> dict:
        call_operator("stop")
        return {"stopped": True}

    @app.post("/api/resume")
    def resume() -> dict:
        call_operator("resume")
        continued = desk.gate.waiting == "operator" and desk.gate.answer("operator", "continue",
                                                                         0.0)
        return {"resumed": True, "continued": continued}

    @app.get("/api/state")
    def state() -> dict:
        try:
            arm: dict = operator.state()
        except Exception as exc:  # noqa: BLE001
            arm = {"error": f"orahd is not reachable: {exc}"}
        with desk.lock:
            run = dict(desk.info)
        return {"arm": arm, "run": run, "waiting": desk.gate.waiting}

    @app.get("/api/history")
    def history(task: str | None = None) -> dict:
        wanted = None
        if task:
            try:
                wanted = resolve_task(task)
            except ValueError:
                wanted = None
        every = read_history(runs)
        rows = every if wanted is None else [r for r in every if r["task"] == wanted]
        tasks = sorted({r["task"] for r in every if isinstance(r["task"], str)})
        return {"task": wanted, "tasks": tasks, "runs": rows}

    @app.get("/frames/{run}/{file:path}")
    def frame(run: str, file: str) -> FileResponse:
        target = _frame_path(runs, run, file)
        if target is None:
            raise HTTPException(404, "no such frame")
        return FileResponse(target, media_type=IMAGE_TYPES[target.suffix.lower()],
                            headers={"Cache-Control": "max-age=3600"})

    return app
