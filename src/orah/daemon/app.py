"""FastAPI app for orahd: the only process that touches the arm and the cameras.

Endpoints are plain `def` functions, so FastAPI runs each in a worker thread: a blocking
move never blocks `/stop`, `/state` or a camera frame served to another client.

Every request is logged with `RunLogger.log_event("request", ...)` under the run named by the
`X-Orah-Run` header (the session log when absent), before the endpoint runs; a malformed or
unknown run id is answered with 400 and nothing else happens.
"""

import contextlib
import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict

from orah import paths
from orah.backends import ArmBackend, CameraBackend, CameraError, make_arm, make_camera
from orah.config import OrahConfig
from orah.kinematics import Kinematics, Pose
from orah.motion import MotionController, MoveResult, controller_limits
from orah.runlog import RunLogger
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


class EventReq(_Body):
    kind: str
    payload: dict = {}


@dataclass(frozen=True)
class Ctx:
    run_id: str | None
    client: str | None


OK = {"ok": True}


def create_app(
    cfg: OrahConfig,
    arm: ArmBackend | None = None,
    cameras: dict[str, CameraBackend] | None = None,
    runs_dir: Path | None = None,
    *,
    tick_s: float = 0.02,
) -> FastAPI:
    """Build the daemon app. A passed `arm` must already be connected; cameras are opened here.

    `app.state` exposes `arm`, `cameras`, `ctl`, `runs` and `shutdown()` (stop and hold,
    close the cameras, disconnect the arm).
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
    cam_locks = {name: threading.Lock() for name in cameras}  # one grab at a time per camera
    for name, cam in cameras.items():
        try:
            cam.open()
        except CameraError as exc:  # served as 503 per frame; the other cameras still work
            runs.log_event("camera_error", {"camera": name, "error": str(exc)})

    def log(kind: str, payload: dict, run_id: str | None) -> None:
        try:
            runs.log_event(kind, payload, run_id)
        except ValueError as exc:  # malformed or unknown run id
            raise HTTPException(400, str(exc)) from None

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
        log("request", payload, x_orah_run)
        return Ctx(x_orah_run, x_orah_client)

    app = FastAPI(title="orahd", dependencies=[Depends(request_ctx)])
    RunCtx = Annotated[Ctx, Depends(request_ctx)]  # cached: the request is logged once

    def move(op: str, result: MoveResult, ctx: Ctx) -> dict:
        out = asdict(result)
        log("move", {"op": op, "client": ctx.client, "result": out}, ctx.run_id)
        if result.final_joints:
            try:
                runs.log_state(result.final_joints, ctx.run_id)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
        return out

    # ---- status ------------------------------------------------------------------------

    @app.get("/health")
    def health() -> dict:
        return {"ok": True, "moving": ctl.moving}

    @app.get("/state")
    def state() -> dict:
        return ctl.state()

    # ---- motion ------------------------------------------------------------------------

    @app.post("/move/joints")
    def move_joints(req: JointsReq, ctx: RunCtx) -> dict:
        return move("joints", ctl.move_joints(req.joints, req.speed_scale), ctx)

    @app.post("/move/ee")
    def move_ee(req: EEReq, ctx: RunCtx) -> dict:
        return move("ee", ctl.move_ee(Pose(req.xyz, req.rpy), req.speed_scale), ctx)

    @app.post("/move/delta")
    def move_delta(req: DeltaReq, ctx: RunCtx) -> dict:
        return move("delta", ctl.move_delta(req.dxyz, req.drpy, req.speed_scale), ctx)

    @app.post("/gripper")
    def gripper(req: GripperReq, ctx: RunCtx) -> dict:
        return move("gripper", ctl.gripper(req.opening), ctx)

    @app.post("/home")
    def home(ctx: RunCtx) -> dict:
        return move("home", ctl.home(), ctx)

    @app.post("/stop")
    def stop() -> dict:
        ctl.stop()
        return OK

    @app.post("/resume")
    def resume() -> dict:
        ctl.resume()
        return OK

    @app.post("/relax")
    def relax() -> dict:
        ctl.relax()
        return OK

    @app.post("/heartbeat")
    def heartbeat() -> dict:
        ctl.heartbeat()
        return OK

    # ---- cameras -----------------------------------------------------------------------

    @app.get("/cameras")
    def camera_list() -> dict:
        return {"cameras": list(cameras)}

    @app.get("/cameras/{name}/frame")
    def frame(name: str, ctx: RunCtx) -> Response:
        cam = cameras.get(name)
        if cam is None:
            raise HTTPException(404, f"unknown camera {name!r}; known: {list(cameras)}")
        try:
            with cam_locks[name]:
                image = cam.grab()
        except Exception as exc:  # noqa: BLE001 - a driver failure must not kill the daemon
            error = str(exc) if isinstance(exc, CameraError) else f"{type(exc).__name__}: {exc}"
            log("camera_error", {"camera": name, "error": error}, ctx.run_id)
            return JSONResponse({"camera": name, "error": error}, status_code=503)
        try:
            rel = runs.log_frame(name, image, ctx.run_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        base = runs.runs_dir / ctx.run_id if ctx.run_id else runs.runs_dir
        return Response((base / rel).read_bytes(), media_type="image/jpeg")

    # ---- runs and events ---------------------------------------------------------------

    @app.post("/runs")
    def start_run(req: RunReq) -> dict:
        run_id = runs.start_run(req.task, req.agent, req.client)
        ctl.resume()  # a new run starts with the stop latch cleared (R17)
        log("run_start", {"task": req.task, "agent": req.agent, "client": req.client}, run_id)
        return {"run_id": run_id}

    @app.post("/runs/{run_id}/end")
    def end_run(run_id: str, req: EndReq) -> dict:
        try:
            runs.end_run(run_id, req.verdict)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return OK

    @app.post("/runs/{run_id}/verdict")
    def verdict(run_id: str, req: VerdictReq) -> dict:
        try:
            runs.set_verdict(run_id, req.verdict)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None
        return OK

    @app.post("/events")
    def event(req: EventReq, ctx: RunCtx) -> dict:
        log(req.kind, req.payload, ctx.run_id)
        return OK

    def shutdown() -> None:
        try:
            ctl.stop()  # halt any move and hold
        finally:
            for cam in cameras.values():
                with contextlib.suppress(Exception):  # best effort while shutting down
                    cam.close()
            arm.disconnect()

    app.state.arm = arm
    app.state.cameras = cameras
    app.state.ctl = ctl
    app.state.runs = runs
    app.state.shutdown = shutdown
    return app
