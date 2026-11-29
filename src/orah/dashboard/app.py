"""Dashboard server: hosts one run engine at a time and relays it to the page over SSE.

The browser talks only to this server. The server talks to orahd itself, as the operator
client "dashboard" (not an agent client, so its Resume is accepted; orahd refuses any request
carrying an Origin header, R25). Like orahd, this server refuses foreign `Host` headers while
bound to loopback; on top of that it refuses requests whose `Origin` is not its own page.

Gate answers are bound to the wait they answer (R39): each wait is opened by an event
(`inference_requested` for acceptance, `phase: judging`, `phase: paused`) and the page posts
that event's `seq` with its answer; any other seq is a stale answer (409).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from orah import paths
from orah.agent.engine import (
    ENDED_BY_OPERATOR,
    JUDGE_MODES,
    RUN_MODES,
    STEP_LIMIT_REASON,
    Event,
    RunRefused,
)
from orah.agent.tasks import resolve_task
from orah.config import OrahConfig
from orah.library import library_counts
from orah.netguard import LOOPBACK_HOSTS, host_name, is_loopback

STATIC = Path(__file__).parent / "static"
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
_RUN_ID = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
END_JOIN_S = 30.0  # how long shutdown waits for the engine to end the run (arm stopped first)
LIVE_CHARS = 40000  # the live (still being written) reasoning kept for the page
MAX_EVENTS = 5000  # per run; older events are dropped and replay starts with a marker
EXIT_VERDICT = {"solved": None, "note": "interrupted: dashboard exit"}
ARM_FIELDS = ("stop_latched", "latched_by", "stop_reason", "moving", "torque", "error")
CSP = ("default-src 'self'; script-src 'self'; style-src 'self' https://fonts.googleapis.com; "
       "font-src https://fonts.gstatic.com; img-src 'self' data:; connect-src 'self'; "
       "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")

EngineFactory = Callable[["DashboardGate", Callable[[Event], None], str], Any]


def _log(msg: str) -> None:
    print(f"orah dashboard: {msg}", file=sys.stderr, flush=True)


class DashboardGate:
    """`Gate` answered from the page: each wait blocks until the matching POST arrives.

    `open(kind, seq)` records the event that opened the next wait of `kind`; `answer` is
    delivered only to that wait. `end()` makes the active wait, and every later one, return
    its "end" answer at once.
    """

    KINDS = ("acceptance", "judge", "operator")

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._waiting: str | None = None
        self._answer: Any = None
        self._ended = False
        self._open: dict[str, int | None] = dict.fromkeys(self.KINDS)
        self._held: dict[str, tuple[int, Any]] = {}  # R41: answered before its wait began
        self.reason: str | None = None  # of the last operator pause

    @property
    def waiting(self) -> str | None:
        return self._waiting

    def opened(self) -> dict[str, int | None]:
        with self._cv:
            return dict(self._open)

    def open(self, kind: str, seq: int, reason: str | None = None) -> None:
        with self._cv:
            self._open[kind] = seq
            held = self._held.get(kind)
            if held is not None and held[0] != seq:  # a newer request: the old answer is void
                del self._held[kind]
            if kind == "operator":
                self.reason = reason
            self._cv.notify_all()

    def _wait(self, kind: str) -> Any:
        with self._cv:
            if self._ended:
                return None
            held = self._held.pop(kind, None)
            if held is not None and held[0] == self._open.get(kind):
                self._open[kind] = None  # consumed
                return held[1]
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

    def answer(self, kind: str, value: Any, seq: int | None) -> str | None:
        """Deliver `value` to the wait of `kind` opened by event `seq`. None on success, else
        why not. The page draws its panel at the opening event, which may come before the
        engine starts waiting (with judge "both" the critic runs first): such an answer is
        held for that same wait and dropped if a newer opening event or end() comes first."""
        with self._cv:
            if seq is None or self._open.get(kind) != seq or (
                    self._held.get(kind, (None,))[0] == seq):
                return "stale answer: that request is no longer open"
            if self._ended:
                return "the run is ending"
            if self._waiting == kind and self._answer is None:
                self._answer = value
                self._open[kind] = None  # consumed: a repeated click is stale
                self._cv.notify_all()
            else:
                self._held[kind] = (seq, value)
            return None

    def end(self) -> None:
        with self._cv:
            self._ended = True
            self._held.clear()
            self._cv.notify_all()


class SayBody(BaseModel):
    text: str


class RunBody(BaseModel):
    task: str
    judge: str = "human"
    agent: str | None = None  # an agent from the config; None is the dashboard's default
    mode: str = "explore"  # or "inference": one attempt from the saved library and plan


class SeqBody(BaseModel):
    seq: int | None = None


class RejectBody(SeqBody):
    note: str = ""


class VerdictBody(SeqBody):
    solved: bool | None
    note: str = ""


def _daemon_url(cfg: OrahConfig) -> str:
    host = cfg.daemon.host if cfg.daemon.host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    return f"http://{host}:{cfg.daemon.port}"


class _Desk:
    """The live run: its engine thread, gate and event log (replayed to every new stream),
    plus the cached arm state pushed to every stream."""

    def __init__(self, factory: EngineFactory, operator: Any, max_events: int,
                 end_join_s: float):
        self.factory = factory
        self.operator = operator
        self.end_join_s = end_join_s
        self.max_events = max_events
        self.lock = threading.Lock()
        self.gen = 0  # bumps on every new run; streams then reset and replay
        self.seq = 0
        self.events: deque[dict] = deque(maxlen=max_events)
        self.live: dict | None = None  # reasoning or text of the turn being written
        self.live_ver = 0
        self.thread: threading.Thread | None = None
        self.engine: Any = None
        self._engine_closed = False
        self.gate = DashboardGate()
        self.info: dict = {"running": False, "ending": False, "task": None, "judge": None,
                           "run_id": None, "phase": "idle"}
        self.run_seq0 = 1  # seq of the current run's first event
        self.arm: dict | None = None
        self.arm_ver = 0
        self.closing = threading.Event()
        self.stop_pool = ThreadPoolExecutor(2, thread_name_prefix="orah-dash-stop")

    # ---- events --------------------------------------------------------------------------

    def _append_locked(self, t: float, phase: str, kind: str, data: dict) -> None:
        self.seq += 1
        if kind == "phase":
            self.info["phase"] = data.get("phase", phase)
        run_id = getattr(self.engine, "run_id", None)
        if run_id:
            self.info["run_id"] = run_id
        self.events.append({"seq": self.seq, "t": t, "phase": phase, "kind": kind,
                            "run_id": self.info["run_id"], "data": data})
        # R39: the event that opens a gate wait names it
        if kind == "inference_requested":
            self.gate.open("acceptance", self.seq)
        elif kind == "phase" and data.get("phase") == "judging":
            self.gate.open("judge", self.seq)
        elif kind == "phase" and data.get("phase") == "paused":
            self.gate.open("operator", self.seq, data.get("reason"))

    def on_event(self, ev: Event) -> None:
        with self.lock:
            if ev.kind == "live_delta":  # the turn being written: a side channel, not the log
                kind = ev.data.get("kind", "reasoning")
                if self.live is None or self.live["kind"] != kind:
                    self.live = {"kind": kind, "text": ""}
                self.live["text"] = (self.live["text"] + str(ev.data.get("text", "")))[-LIVE_CHARS:]
                self.live_ver += 1
                return
            if ev.kind in ("thinking", "assistant_text", "tool_call", "model_wait") and self.live:
                self.live = None
                self.live_ver += 1
            self._append_locked(ev.t, ev.phase, ev.kind, ev.data)

    def local(self, kind: str, data: dict) -> None:
        with self.lock:
            self._append_locked(time.time(), self.info["phase"], kind, data)

    # ---- arm state -----------------------------------------------------------------------

    def poll_arm(self, every_s: float) -> None:
        """Poller loop; runs on a daemon thread so a /state call stuck on orahd's timeout
        never holds interpreter exit."""
        while not self.closing.is_set():
            self.refresh_arm()
            self.closing.wait(every_s)

    def refresh_arm(self) -> None:
        try:
            st = self.operator.state()
            arm = {k: st.get(k) for k in ARM_FIELDS if k != "error"}
        except Exception as exc:  # noqa: BLE001 - orahd down: shown on the page
            arm = {"error": f"orahd is not reachable: {exc}"}
        with self.lock:
            if arm != self.arm:
                self.arm = arm
                self.arm_ver += 1

    # ---- run -----------------------------------------------------------------------------

    def start(self, task: str, judge: str, agent: str | None = None,
              mode: str = "explore") -> None:
        with self.lock:
            if self.info["running"]:
                raise HTTPException(409, "a run is already in progress; end it first")
            self.gen += 1
            self.events = deque(maxlen=self.max_events)
            self.live = None
            self.live_ver += 1
            self.engine = None
            self._engine_closed = False
            self.gate = DashboardGate()
            self.info = {"running": True, "ending": False, "task": task, "judge": judge,
                         "agent": agent, "mode": mode, "run_id": None, "phase": "starting"}
            gate = self.gate
            self.run_seq0 = self.seq + 1
            self._append_locked(time.time(), "starting", "run",
                                {"task": task, "judge": judge, "agent": agent, "mode": mode})
        self.thread = threading.Thread(target=self._work, args=(task, judge, gate, agent, mode),
                                       name="orah-dashboard-run", daemon=True)
        self.thread.start()

    def _close_engine(self, engine: Any) -> None:
        """Release the engine's per-run resources once (worker or server exit, whichever
        comes first)."""
        with self.lock:
            if self._engine_closed or engine is None:
                return
            self._engine_closed = True
        close = getattr(engine, "close", None)
        if close is not None:
            try:
                close()
            except Exception as exc:  # noqa: BLE001
                self.local("error", {"message": f"cleanup failed: {exc}"})

    def _work(self, task: str, judge: str, gate: DashboardGate, agent: str | None = None,
              mode: str = "explore") -> None:
        engine = None
        try:
            engine = self.factory(gate, self.on_event, judge, agent=agent)
            with self.lock:
                self.engine = engine
                ending = self.info["ending"]
            if ending:  # End pressed while the engine was being built
                engine.cancel(halt=self.operator.stop)
            engine.run(task, mode=mode)
        except RunRefused as exc:
            self.local("error", {"message": str(exc)})
        except Exception as exc:  # noqa: BLE001 - shown on the page; the server keeps serving
            self.local("error", {"message": f"run failed: {type(exc).__name__}: {exc}"})
        finally:
            self._close_engine(engine)
            with self.lock:
                self.info["running"] = False
                self.info["ending"] = False
                self._append_locked(time.time(), self.info["phase"], "closed", {})

    def end(self) -> None:
        with self.lock:
            if not self.info["running"]:
                raise HTTPException(409, "no run in progress")
            self.info["ending"] = True
            engine = self.engine
            self._append_locked(time.time(), self.info["phase"], "ending", {})
        self.gate.end()
        if engine is not None:  # stops the arm now (as the operator) and interrupts the cell
            engine.cancel(halt=self.operator.stop)

    def answer(self, kind: str, value: Any, seq: int | None) -> None:
        why = self.gate.answer(kind, value, seq)
        if why is not None:
            raise HTTPException(409, why)

    def shutdown(self) -> None:
        """Server exit: end the run (which stops the arm and interrupts the code at once) and
        give the engine time to clean up. If it does not return (a hung model call), stop the
        arm again, shut its kernel down and end the run in orahd as the operator."""
        self.closing.set()
        thread = self.thread
        if thread is not None and thread.is_alive():
            try:
                self.end()
            except HTTPException:
                pass
            thread.join(self.end_join_s)
            if thread.is_alive():
                self._abandon_run()
        self.stop_pool.shutdown(wait=False)

    def _abandon_run(self) -> None:
        engine = self.engine
        run_id = getattr(engine, "run_id", None)
        _log(f"the engine did not finish within {self.end_join_s:.0f} s; stopping the arm")
        try:
            self.operator.stop()
        except Exception as exc:  # noqa: BLE001
            _log(f"could not stop the arm: {exc}")
        self._close_engine(engine)  # kills the code kernel so no cell keeps commanding
        if not run_id:
            return
        try:
            self.operator.run_id = run_id
            if self.operator.end_run(dict(EXIT_VERDICT)) is False:
                _log(f"run {run_id} had already ended; its verdict is kept")
            else:
                _log(f"run {run_id} ended: {EXIT_VERDICT['note']}")
        except Exception as exc:  # noqa: BLE001
            _log(f"could not end run {run_id} in orahd ({exc}); it stays open")
        finally:
            self.operator.run_id = None

    # ---- stream --------------------------------------------------------------------------

    async def stream(self, request: Request):
        gen, last_seq, arm_ver, idle_since = None, 0, 0, time.monotonic()
        live_ver = 0
        yield "retry: 2000\n\n"
        while not self.closing.is_set():
            out: list[str] = []
            with self.lock:
                if self.gen != gen:
                    gen, last_seq = self.gen, 0
                    out.append("event: reset\ndata: {}\n\n")
                if self.arm_ver != arm_ver:
                    arm_ver = self.arm_ver
                    out.append(f"event: arm\ndata: {json.dumps(self.arm, default=str)}\n\n")
                if self.events:
                    first = self.events[0]["seq"]
                    expected = max(last_seq + 1, self.run_seq0)
                    if first > expected:  # the bounded log dropped events
                        out.append("data: " + json.dumps(
                            {"seq": first - 1, "t": time.time(), "phase": self.info["phase"],
                             "kind": "truncated", "run_id": self.info["run_id"],
                             "data": {"dropped": first - expected}}) + "\n\n")
                    last_seq = max(last_seq, first - 1)
                    new = [self.events[i] for i in range(last_seq - first + 1, len(self.events))]
                else:
                    new = []
            for ev in new:
                out.append(f"id: {ev['seq']}\ndata: {json.dumps(ev, default=str)}\n\n")
                last_seq = ev["seq"]
            with self.lock:
                if self.live_ver != live_ver:
                    live_ver = self.live_ver
                    out.append(f"event: live\ndata: {json.dumps(self.live)}\n\n")
            if out:
                for chunk in out:
                    yield chunk
                idle_since = time.monotonic()
                continue
            if await request.is_disconnected():
                break
            if time.monotonic() - idle_since > 15:
                idle_since = time.monotonic()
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
        raw = timing.get("attempts")
        attempts = [{"inference_s": _num(a.get("inference_s")), "solved": a.get("solved")}
                    for a in (raw if isinstance(raw, list) else []) if isinstance(a, dict)]
        rows.append({
            "run_id": meta.get("run_id", meta_path.parent.name),
            "task": meta.get("task"),
            "agent": meta.get("agent"),
            "start": meta.get("started"),
            "explore_s": _num(timing.get("explore_s")),
            "first_request_s": _num(timing.get("first_request_s")),
            "attempts": attempts,
            "tokens": _tokens_total(timing.get("tokens")),
            "solved": verdict.get("solved"),
        })
    rows.sort(key=lambda r: (str(r["start"] or ""), str(r["run_id"])))
    return rows


def _tokens_total(raw) -> int | None:
    """Input plus output tokens over all phases; None for runs recorded before tokens were."""
    if not isinstance(raw, dict):
        return None
    return sum(int(v.get(k, 0) or 0) for v in raw.values() if isinstance(v, dict)
               for k in ("input", "output"))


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
    arm_poll_s: float = 1.0,
    max_events: int = MAX_EVENTS,
    end_join_s: float = END_JOIN_S,
    agent: str | None = None,
    library_dir: Path | None = None,
    max_tokens: int | None = None,
) -> FastAPI:
    """The dashboard app. `engine_factory(gate, on_event, judge, agent=name)` builds a fresh
    engine for each run, with the agent picked on the page (None: the default) (with `run(task)`, `cancel()`, `run_id`, and optionally `close()` called once
    after the run to release per-run resources such as the code session)."""
    if operator is None:
        from orah.sdk import Robot

        operator = Robot(_daemon_url(cfg), client="dashboard",
                         heartbeat_timeout_s=cfg.daemon.heartbeat_timeout_s)
    runs = Path(runs_dir) if runs_dir is not None else paths.runs_dir()
    desk = _Desk(engine_factory, operator, max_events, end_join_s)
    check_host = is_loopback(host)
    origins = {f"http://{h}:{port}" for h in ("127.0.0.1", "localhost", "[::1]")}
    if not check_host:
        origins.add(f"http://{host}:{port}")

    @asynccontextmanager
    async def lifespan(_app):
        threading.Thread(target=desk.poll_arm, args=(arm_poll_s,), name="orah-dash-poll",
                         daemon=True).start()
        try:
            yield
        finally:
            desk.closing.set()
            # a dedicated thread: the default pool may be full of blocked requests
            done = threading.Event()
            threading.Thread(target=lambda: (desk.shutdown(), done.set()),
                             name="orah-dashboard-exit", daemon=True).start()
            while not done.is_set():
                await asyncio.sleep(0.05)

    app = FastAPI(title="orah dashboard", lifespan=lifespan)
    app.state.desk = desk

    @app.middleware("http")
    async def same_origin_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin is not None and origin not in origins:
            return JSONResponse({"detail": f"refused: Origin {origin!r} is not this dashboard"},
                                status_code=403)
        if check_host:
            name = host_name(request.headers.get("host", ""))
            if name not in LOOPBACK_HOSTS:
                return JSONResponse(
                    {"detail": f"refused: Host {name!r} is not localhost, 127.0.0.1 or [::1]"},
                    status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    def call_operator(action: str) -> None:
        try:
            getattr(operator, action)()
        except Exception as exc:  # noqa: BLE001 - orahd down or refused: tell the page
            raise HTTPException(502, f"orahd {action} failed: {exc}") from None

    def arm_latched() -> tuple[bool, dict]:
        try:
            st = operator.state()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"orahd is not reachable: {exc}") from None
        return bool(st.get("stop_latched")), st

    @app.get("/")
    def page() -> Response:
        # versioned asset links and no caching: an updated ORAH never shows a stale page
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        for name in ("style.css", "app.js"):
            v = int((STATIC / name).stat().st_mtime)
            html = html.replace(f"/static/{name}", f"/static/{name}?v={v}")
        return Response(html, media_type="text/html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.post("/api/runs")
    def start_run(body: RunBody) -> dict:
        try:
            task = resolve_task(body.task)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        if body.judge not in JUDGE_MODES:
            raise HTTPException(400, f"judge must be one of {', '.join(JUDGE_MODES)}")
        if body.agent is not None:
            a = cfg.agents.get(body.agent)
            if a is None:
                raise HTTPException(400, f"unknown agent {body.agent!r}; configured: "
                                         f"{', '.join(cfg.agents)}")
            if a.kind == "api" and not os.environ.get(a.key_env or ""):
                raise HTTPException(400, f"agent {body.agent} needs {a.key_env}: add it to .env "
                                         "(see .env.example) and restart orah run")
        if body.mode not in RUN_MODES:
            raise HTTPException(400, f"mode must be one of {', '.join(RUN_MODES)}")
        if body.mode == "inference" and sum(library_counts(paths.library_dir())) == 0:
            raise HTTPException(400, "inference mode needs a library: the current one is "
                                     "empty (explore first, or `orah library load <name>`)")
        if desk.info["running"]:
            raise HTTPException(409, "a run is already in progress; end it first")
        latched, st = arm_latched()
        if latched:
            raise HTTPException(409, f"the arm is stopped (by {st.get('latched_by') or 'unknown'})"
                                     "; press Resume, then start the run")
        desk.start(task, body.judge, body.agent, body.mode)
        return {"task": task, "judge": body.judge, "mode": body.mode,
                "agent": body.agent or agent or cfg.default_agent}

    @app.get("/api/events")
    def events(request: Request) -> StreamingResponse:
        return StreamingResponse(desk.stream(request), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/accept")
    def accept(body: SeqBody) -> dict:
        desk.answer("acceptance", ("accept", None), body.seq)
        return {"ok": True}

    @app.post("/api/reject")
    def reject(body: RejectBody) -> dict:
        desk.answer("acceptance", ("reject", body.note.strip() or "rejected by the operator"),
                    body.seq)
        return {"ok": True}

    @app.post("/api/verdict")
    def verdict(body: VerdictBody) -> dict:
        desk.answer("judge", {"solved": body.solved, "note": body.note.strip(),
                              "judge": "human"}, body.seq)
        return {"ok": True}

    @app.post("/api/continue")
    def continue_(body: SeqBody) -> dict:
        """R40: answer a pause with "continue" (more explore steps, or carry on after the
        operator resumed the arm). Never touches the arm."""
        latched, _ = arm_latched()
        if latched:
            raise HTTPException(409, "the arm is stopped, press Resume first")
        desk.answer("operator", "continue", body.seq)
        return {"ok": True}

    @app.post("/api/say")
    def say(body: SayBody) -> dict:
        """Send the agent a message; it reads it at its next model turn."""
        text = body.text.strip()
        if not text:
            raise HTTPException(400, "empty message")
        with desk.lock:
            engine = desk.engine if desk.info.get("running") else None
        if engine is None or not hasattr(engine, "say"):
            raise HTTPException(409, "no run in progress")
        engine.say(text[:4000])
        return {"queued": True}

    @app.post("/api/end")
    def end() -> dict:
        desk.end()
        return {"ending": True}

    @app.post("/api/stop")
    async def stop() -> dict:
        # its own executor: a stop never queues behind other (possibly blocked) requests
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(desk.stop_pool, operator.stop)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"orahd stop failed: {exc}") from None
        try:  # fire and forget; the pool is gone once the server exits
            loop.run_in_executor(desk.stop_pool, desk.refresh_arm)
        except RuntimeError:
            pass
        return {"stopped": True}

    @app.post("/api/resume")
    def resume() -> dict:
        """R40: resume the arm. Only an arm-stop pause (not a step-limit pause) also
        continues, since resuming the arm is what that pause waits for."""
        call_operator("resume")
        desk.refresh_arm()
        gate = desk.gate
        continued = False
        if gate.waiting == "operator" and gate.reason != STEP_LIMIT_REASON:
            continued = gate.answer("operator", "continue",
                                    gate.opened()["operator"]) is None
        return {"resumed": True, "continued": continued}

    @app.get("/api/info")
    def info() -> dict:
        """Which agent and model runs; shown in the masthead."""
        name = agent or cfg.default_agent
        a = cfg.agents.get(name) if name else None
        if a is None:
            return {"agent": name, "model": None, "where": None, "max_tokens": max_tokens}
        where = a.endpoint if a.kind == "local" else a.provider
        return {"agent": name, "model": a.model, "kind": a.kind, "where": where,
                "max_tokens": max_tokens}

    @app.get("/api/agents")
    def agents() -> dict:
        """The agents to pick from for the next run, and whether each has its key."""
        rows = []
        for name, a in cfg.agents.items():
            rows.append({"name": name, "model": a.model, "kind": a.kind,
                         "where": a.endpoint if a.kind == "local" else a.provider,
                         "key_env": a.key_env,
                         "ready": a.kind == "local" or bool(os.environ.get(a.key_env or ""))})
        return {"default": agent or cfg.default_agent, "agents": rows}

    @app.post("/api/relax")
    def relax() -> dict:
        """Torque off: the arm goes limp (the page asks the operator to support it first)."""
        call_operator("relax")
        desk.refresh_arm()
        return {"relaxed": True}

    @app.post("/api/home")
    def home() -> dict:
        """Clear a stop and move to the home pose. Refused during a run, so the agent never
        gets its arm back by accident."""
        with desk.lock:
            running = bool(desk.info.get("running"))
        if running:
            raise HTTPException(409, "end the run first, then move home")
        call_operator("resume")
        try:
            res = operator.home()
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(502, f"orahd home failed: {exc}") from None
        desk.refresh_arm()
        status = getattr(res, "status", str(res))
        if status != "done":
            raise HTTPException(409, f"home {status}: {getattr(res, 'reason', '') or ''}".strip())
        return {"status": status}

    @app.get("/api/state")
    def state() -> dict:
        with desk.lock:
            run = dict(desk.info)
            arm = desk.arm
        return {"arm": arm, "run": run, "waiting": desk.gate.waiting,
                "open": desk.gate.opened(), "pause_reason": desk.gate.reason}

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

    @app.get("/api/library")
    def library() -> dict:
        """How many skills and notes the agent has saved (they carry over between runs)."""
        from orah.library import library_counts

        skills, notes = library_counts(Path(library_dir) if library_dir is not None
                                       else paths.library_dir())
        return {"skills": skills, "notes": notes}

    @app.get("/api/trace/{run}")
    def trace(run: str) -> Response:
        """The run's reasoning trace as Markdown, downloaded as <run>-trace.md."""
        from orah.trace import trace_markdown, transcripts

        folder = runs / run
        if not _RUN_ID.match(run) or not transcripts(folder):
            raise HTTPException(404, "no trace for that run")
        return Response(trace_markdown(folder), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{run}-trace.md"'})

    @app.get("/frames/{run}/{file:path}")
    def frame(run: str, file: str) -> FileResponse:
        target = _frame_path(runs, run, file)
        if target is None:
            raise HTTPException(404, "no such frame")
        return FileResponse(target, media_type=IMAGE_TYPES[target.suffix.lower()],
                            headers={"Cache-Control": "max-age=3600"})

    return app


class DashboardServer(uvicorn.Server):
    """uvicorn server that closes the event streams as soon as an exit signal arrives
    (an open SSE tab would otherwise hold graceful shutdown, so the lifespan exit that
    ends the run never ran). A second signal stops the arm right away."""

    def __init__(self, config: uvicorn.Config, desk: _Desk):
        super().__init__(config)
        self.desk = desk
        self._signals = 0

    def handle_exit(self, sig, frame) -> None:
        self._signals += 1
        self.desk.closing.set()
        if self._signals > 1 and self.desk.thread is not None and self.desk.thread.is_alive():
            t = threading.Thread(target=self.desk.operator.stop, daemon=True)
            t.start()
            t.join(3.0)
        super().handle_exit(sig, frame)


def make_server(app: FastAPI, host: str, port: int, log_level: str = "warning"
                ) -> DashboardServer:
    """The dashboard's uvicorn server; open streams get at most 2 s on exit."""
    config = uvicorn.Config(app, host=host, port=port, log_level=log_level,
                            timeout_graceful_shutdown=2)
    return DashboardServer(config, app.state.desk)


def serve_dashboard(app: FastAPI, host: str, port: int) -> None:
    make_server(app, host, port).run()
