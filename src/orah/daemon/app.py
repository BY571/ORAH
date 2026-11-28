"""FastAPI app for orahd: the only process that touches the arm and the cameras.

Concurrency: moves, frames and reads are plain `def` endpoints (FastAPI worker threads), so a
blocking move never blocks another client. `/stop`, `/resume`, `/relax` and `/heartbeat` are
async and run on a small dedicated executor (or inline for heartbeat), never waiting for a
slot in the shared worker pool: a stop cannot be starved by busy workers.

Logging: every request except `/heartbeat` is logged as a "request" event under the run named
by `X-Orah-Run` (the session log when absent).
- Moves, frames and `/events` write run data, so they check the run id first: a malformed or
  unknown id is answered with 400 and nothing moves.
- Control endpoints (`/stop`, `/resume`, `/relax`) act first and log afterwards, best
  effort: a bad run id goes to the session log with `bad_run_id`, a failing disk is a stderr
  warning. Logging never blocks or fails a stop, and a finished move always returns its
  MoveResult.

Browser safety: any request carrying an `Origin` header is refused (403), and while the
daemon is bound to a loopback address the `Host` header must be localhost, 127.0.0.1 or
[::1] (any port), which defeats DNS rebinding.
"""

import asyncio
import contextlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

import cv2
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict

from orah import paths
from orah.backends import ArmBackend, CameraBackend, CameraError, make_arm, make_camera
from orah.config import OrahConfig
from orah.kinematics import Kinematics, Pose
from orah.motion import (
    AGENT_CLIENTS,
    OPERATOR_ONLY_RESUME,
    MotionController,
    MoveResult,
    controller_limits,
)
from orah.netguard import LOOPBACK_HOSTS, host_name, is_loopback
from orah.runlog import RunAlreadyEnded, RunLogger
from orah.safety import Envelope

Vec3 = tuple[float, float, float]
_MAX_LOGGED_BODY = 4000


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class JointsReq(_Body):
    joints: dict[str, float]
    speed_scale: float = 1.0


class EEReq(_Body):
    xyz: Vec3
    rpy: Vec3 | None = None
    speed_scale: float = 1.0


class DeltaReq(_Body):
    dxyz: Vec3
    drpy: Vec3 | None = None
    speed_scale: float = 1.0


class GripperReq(_Body):
    opening: float


class RunReq(_Body):
    task: str
    agent: str
    client: str


class EndReq(_Body):
    verdict: dict | None = None


class VerdictReq(_Body):
    verdict: dict


class ResumeReq(_Body):
    stop_id: int | None = None


class EventReq(_Body):
    kind: str
    payload: dict = {}


@dataclass(frozen=True)
class Ctx:
    run_id: str | None
    client: str | None
    request: dict  # the "request" event payload


OK = {"ok": True}
CAMERA_CLOSE_WAIT_S = 1.0
SHUTDOWN_VERDICT = {"solved": None, "note": "orahd shut down"}


def _warn(msg: str) -> None:
    print(f"orahd: warning: {msg}", file=sys.stderr, flush=True)


def create_app(
    cfg: OrahConfig,
    arm: ArmBackend | None = None,
    cameras: dict[str, CameraBackend] | None = None,
    runs_dir: Path | None = None,
    *,
    tick_s: float = 0.02,
    bind_host: str | None = None,
) -> FastAPI:
    """Build the daemon app. A passed `arm` must already be connected; cameras are opened here.

    `bind_host` (default `cfg.daemon.host`) is the address the server listens on; the Host
    header is checked only when it is a loopback address.

    `app.state` exposes `arm`, `cameras`, `ctl`, `runs` and `shutdown()` (stop and hold, end
    the active run with SHUTDOWN_VERDICT, close the cameras, disconnect the arm with torque
    left on).
    """
    if arm is None:
        arm = make_arm(cfg.robot)
        arm.connect()
    if cameras is None:
        cameras = {name: make_camera(name, c) for name, c in cfg.cameras.items()}
    runs = RunLogger(runs_dir if runs_dir is not None else paths.runs_dir())
    kin = Kinematics()
    envelope = Envelope(cfg.robot, kin, controller_limits(arm))
    ctl = MotionController(
        arm, envelope, kin, cfg.robot, cfg.daemon.heartbeat_timeout_s, tick_s=tick_s
    )
    check_host = is_loopback(bind_host if bind_host is not None else cfg.daemon.host)
    control_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="orahd-control")
    cam_locks = {name: threading.Lock() for name in cameras}  # one grab at a time per camera

    def best_effort(kind: str, payload: dict, run_id: str | None) -> None:
        """Log without ever failing the caller: bad run id -> session log, I/O error -> stderr."""
        try:
            try:
                runs.log_event(kind, payload, run_id)
            except ValueError as exc:
                runs.log_event(kind, {**payload, "bad_run_id": run_id, "error": str(exc)}, None)
        except (OSError, ValueError) as exc:
            _warn(f"could not log {kind!r} event: {exc}")

    def strict(kind: str, payload: dict, run_id: str | None) -> None:
        """Log, answering 400 for a malformed or unknown run id; an I/O error only warns."""
        try:
            runs.log_event(kind, payload, run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError as exc:
            _warn(f"could not log {kind!r} event: {exc}")

    for name, cam in cameras.items():
        try:
            cam.open()
        except CameraError as exc:  # served as 503 per frame; the other cameras still work
            best_effort("camera_error", {"camera": name, "error": str(exc)}, None)

    async def request_ctx(
        request: Request,
        x_orah_run: str | None = Header(None),
        x_orah_client: str | None = Header(None),
    ) -> Ctx:
        raw = await request.body()
        body = None
        if raw:
            try:
                body = json.loads(raw)
            except ValueError:
                body = raw[:_MAX_LOGGED_BODY].decode("utf-8", errors="replace")
        payload = {
            "method": request.method,
            "path": request.url.path,
            "client": x_orah_client,
            "body": body,
        }
        return Ctx(x_orah_run, x_orah_client, payload)

    RunCtx = Annotated[Ctx, Depends(request_ctx)]
    app = FastAPI(title="orahd")

    @app.middleware("http")
    async def refuse_browsers(request: Request, call_next):
        if "origin" in request.headers:
            return JSONResponse(
                {"detail": "refused: requests with an Origin header (from a web page) are not "
                 "accepted; orahd is for local clients only"},
                status_code=403,
            )
        if check_host:
            host = host_name(request.headers.get("host", ""))
            if host not in LOOPBACK_HOSTS:
                return JSONResponse(
                    {"detail": f"refused: Host {host!r} is not localhost, 127.0.0.1 or [::1]; "
                     "bind daemon.host to a non-loopback address to serve other hosts"},
                    status_code=403,
                )
        return await call_next(request)

    def move(op: str, run, ctx: Ctx) -> dict:
        strict("request", ctx.request, ctx.run_id)  # before moving: a bad run id moves nothing
        result: MoveResult = run()
        if result.final_joints and result.tip_xyz is None:
            try:
                result.tip_xyz = [round(v, 4) for v in kin.fk(result.final_joints).xyz]
            except (KeyError, ValueError):  # partial joints (e.g. a gripper-only reading)
                pass
        out = asdict(result)
        best_effort("move", {"op": op, "client": ctx.client, "result": out}, ctx.run_id)
        if result.final_joints:
            try:
                runs.log_state(result.final_joints, ctx.run_id)
            except (OSError, ValueError) as exc:
                _warn(f"could not log state: {exc}")
        return out

    async def control(action, ctx: Ctx):
        """Run `action` and then log it, on the dedicated control executor; returns its result."""

        def act_then_log():
            out = action()
            best_effort("request", ctx.request, ctx.run_id)
            return out

        return await asyncio.get_running_loop().run_in_executor(control_pool, act_then_log)

    # ---- status ------------------------------------------------------------------------

    @app.get("/health")
    def health(ctx: RunCtx) -> dict:
        out = {
            "ok": True,
            "moving": ctl.moving,
            "heartbeat_timeout_s": cfg.daemon.heartbeat_timeout_s,
        }
        best_effort("request", ctx.request, ctx.run_id)
        return out

    @app.get("/state")
    def state(ctx: RunCtx) -> dict:
        out = ctl.state()
        best_effort("request", ctx.request, ctx.run_id)
        return out

    # ---- motion ------------------------------------------------------------------------

    @app.post("/move/joints")
    def move_joints(req: JointsReq, ctx: RunCtx) -> dict:
        return move("joints", lambda: ctl.move_joints(req.joints, req.speed_scale), ctx)

    @app.post("/move/ee")
    def move_ee(req: EEReq, ctx: RunCtx) -> dict:
        return move("ee", lambda: ctl.move_ee(Pose(req.xyz, req.rpy), req.speed_scale), ctx)

    @app.post("/move/delta")
    def move_delta(req: DeltaReq, ctx: RunCtx) -> dict:
        return move("delta", lambda: ctl.move_delta(req.dxyz, req.drpy, req.speed_scale), ctx)

    @app.post("/gripper")
    def gripper(req: GripperReq, ctx: RunCtx) -> dict:
        return move("gripper", lambda: ctl.gripper(req.opening), ctx)

    @app.post("/home")
    def home(ctx: RunCtx) -> dict:
        return move("home", ctl.home, ctx)

    @app.post("/stop")
    async def stop(ctx: RunCtx) -> dict:
        stop_id, already, previous = await control(lambda: ctl.stop(ctx.client), ctx)
        return {**OK, "stop_id": stop_id, "already_latched": already, "latched_by": previous}

    @app.post("/resume")
    async def resume(ctx: RunCtx, req: ResumeReq | None = None) -> dict:
        """Without `stop_id`: the operator's unconditional resume. With it: clear only the
        latch set by that stop; a later stop, relax or watchdog trip keeps it (R28)."""
        stop_id = req.stop_id if req is not None else None
        if stop_id is None and ctx.client in AGENT_CLIENTS:  # R31: agents never clear a latch
            best_effort("request", {**ctx.request, "refused": OPERATOR_ONLY_RESUME}, ctx.run_id)
            raise HTTPException(403, OPERATOR_ONLY_RESUME)

        def act():
            if ctl.resume(stop_id):
                return {**OK, "resumed": True}
            return {"ok": False, "resumed": False, "latched_by": ctl.latched_by}

        return await control(act, ctx)

    @app.post("/relax")
    async def relax(ctx: RunCtx) -> dict:
        await control(lambda: ctl.relax(ctx.client), ctx)
        return OK

    @app.post("/heartbeat")
    async def heartbeat() -> dict:  # not logged (R24): it is called several times a second
        ctl.heartbeat()
        return OK

    # ---- cameras -----------------------------------------------------------------------

    @app.get("/cameras")
    def camera_list(ctx: RunCtx) -> dict:
        best_effort("request", ctx.request, ctx.run_id)
        return {"cameras": list(cameras)}

    @app.get("/cameras/{name}/frame")
    def frame(name: str, ctx: RunCtx) -> Response:
        strict("request", ctx.request, ctx.run_id)
        cam = cameras.get(name)
        if cam is None:
            raise HTTPException(404, f"unknown camera {name!r}; known: {list(cameras)}")
        try:
            with cam_locks[name]:
                image = cam.grab()
        except Exception as exc:  # noqa: BLE001 - a driver failure must not kill the daemon
            error = str(exc) if isinstance(exc, CameraError) else f"{type(exc).__name__}: {exc}"
            best_effort("camera_error", {"camera": name, "error": error}, ctx.run_id)
            return JSONResponse({"camera": name, "error": error}, status_code=503)
        try:
            rel = runs.log_frame(name, image, ctx.run_id)
            base = runs.runs_dir / ctx.run_id if ctx.run_id else runs.runs_dir
            return Response((base / rel).read_bytes(), media_type="image/jpeg")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError as exc:  # serve the frame even if it could not be logged
            _warn(f"could not log frame from {name!r}: {exc}")
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if not ok:
                raise HTTPException(500, "JPEG encoding failed") from None
            return Response(buf.tobytes(), media_type="image/jpeg")

    # ---- runs and events ---------------------------------------------------------------

    @app.post("/runs")
    def start_run(req: RunReq, ctx: RunCtx) -> dict:
        agent = ctx.client in AGENT_CLIENTS or req.client in AGENT_CLIENTS
        latched_by = ctl.latched_by
        if agent and ctl.stop_latched:  # R45: only an operator's run start clears a stop
            detail = f"the arm is stopped (by {latched_by or 'unknown'}); the operator must resume"
            best_effort("request", {**ctx.request, "refused": detail}, ctx.run_id)
            raise HTTPException(409, detail)
        run_id = runs.start_run(req.task, req.agent, req.client)
        if not agent:
            ctl.resume()  # an operator's new run starts with the stop latch cleared (R17)
        best_effort("request", ctx.request, run_id)
        best_effort("run_start", {"task": req.task, "agent": req.agent, "client": req.client},
                    run_id)
        return {"run_id": run_id}

    @app.post("/runs/{run_id}/end")
    def end_run(run_id: str, req: EndReq, ctx: RunCtx) -> dict:
        best_effort("request", ctx.request, ctx.run_id)
        try:
            runs.end_run(run_id, req.verdict)
        except RunAlreadyEnded as exc:
            raise HTTPException(409, str(exc)) from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return OK

    @app.post("/runs/{run_id}/verdict")
    def verdict(run_id: str, req: VerdictReq, ctx: RunCtx) -> dict:
        best_effort("request", ctx.request, ctx.run_id)
        try:
            runs.set_verdict(run_id, req.verdict)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return OK

    @app.post("/events")
    def event(req: EventReq, ctx: RunCtx) -> dict:
        strict("request", ctx.request, ctx.run_id)
        try:  # namespaced so a client can never forge a daemon event kind
            runs.log_event(f"client.{req.kind}", req.payload, ctx.run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        except OSError as exc:
            raise HTTPException(503, f"could not write the event log: {exc}") from None
        return OK

    def shutdown() -> None:
        try:
            ctl.stop()  # halt any move; the arm holds with torque on
        finally:
            active = runs.active_run()
            if active:  # a run left open would look unfinished forever
                try:
                    runs.end_run(active, dict(SHUTDOWN_VERDICT))
                except (RunAlreadyEnded, OSError, ValueError) as exc:
                    _warn(f"could not end run {active}: {exc}")
            for name, cam in cameras.items():
                locked = cam_locks[name].acquire(timeout=CAMERA_CLOSE_WAIT_S)
                try:
                    with contextlib.suppress(Exception):  # best effort while shutting down
                        cam.close()
                finally:
                    if locked:
                        cam_locks[name].release()
            control_pool.shutdown(wait=False)
            arm.disconnect()  # torque stays on (LeRobotArm: disable_torque_on_disconnect=False)

    app.state.arm = arm
    app.state.cameras = cameras
    app.state.ctl = ctl
    app.state.runs = runs
    app.state.shutdown = shutdown
    return app
