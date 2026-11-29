"""HTTP clients for orahd: `Robot` and `Cameras`, the only API agent code uses.

Non-`done` move results (stopped, rejected, watchdog, error) are returned, never raised, so agent
code can branch on `result.status`. Transport and protocol errors raise `OrahError`.
Heartbeats are sent from a background thread only while a move call is blocked.
"""

import math
import os
import threading
from contextlib import contextmanager

import cv2
import httpx
import numpy as np

from orah.config import ConfigError, load_config
from orah.kinematics import Pose
from orah.motion import AGENT_CLIENTS, OPERATOR_ONLY_RESUME, MoveResult

__all__ = ["Cameras", "MoveResult", "OrahError", "Robot"]

DEFAULT_URL = "http://127.0.0.1:8765"
DEFAULT_HEARTBEAT_TIMEOUT_S = 1.0
MAX_HEARTBEAT_INTERVAL_S = 0.25


# Moves of this process since the last `cell_move_summary()`: the code session prints the
# summary after every cell, so a move that was not done is seen even if the code ignored it.
_MOVES = {"total": 0, "unfinished": []}
MAX_SUMMARY_REASONS = 3


def _record(result: "MoveResult") -> "MoveResult":
    _MOVES["total"] += 1
    if result.status != "done" and len(_MOVES["unfinished"]) < 1000:
        _MOVES["unfinished"].append((result.status, " ".join(str(result.reason).split())[:160]))
    return result


def cell_move_summary() -> str:
    """One line on the moves since the last call that were not done ("" if all were), and
    start counting again."""
    total, bad = _MOVES["total"], _MOVES["unfinished"]
    _MOVES["total"], _MOVES["unfinished"] = 0, []
    if not bad:
        return ""
    groups: dict[tuple[str, str], int] = {}
    for key in bad:
        groups[key] = groups.get(key, 0) + 1
    parts = [f"{st} x{n}" + (f" ({why})" if why else "")
             for (st, why), n in list(groups.items())[:MAX_SUMMARY_REASONS]]
    more = len(groups) - MAX_SUMMARY_REASONS
    if more > 0:
        parts.append(f"{more} other reasons")
    return (f"[robot: {len(bad)} of {total} moves in this cell were not done: {'; '.join(parts)}. "
            "A move that is not done did not reach its target; check .status]")


class OrahError(Exception):
    """orahd is unreachable or answered with an error."""


def _config_or_none():
    try:
        return load_config()
    except ConfigError:
        return None


def _default_url() -> str:
    env = os.environ.get("ORAH_URL")
    if env:
        return env.rstrip("/")
    cfg = _config_or_none()
    if cfg is None:
        return DEFAULT_URL
    host = cfg.daemon.host
    if host in ("0.0.0.0", "::", ""):  # a wildcard bind is reached via loopback
        host = "127.0.0.1"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"http://{host}:{cfg.daemon.port}"


class _Base:
    def __init__(
        self, url: str | None, run_id: str | None, client: str | None, timeout: float | None
    ):
        self.url = (url or _default_url()).rstrip("/")
        self.run_id = run_id if run_id is not None else os.environ.get("ORAH_RUN_ID")
        # the code kernel sets ORAH_CLIENT=code, so a Robot() built by agent code is an agent
        self.client = client or os.environ.get("ORAH_CLIENT") or "sdk"
        # Plain client: no Origin header is ever sent (orahd refuses any), Host is the loopback URL.
        self._http = httpx.Client(base_url=self.url, timeout=timeout)

    def _headers(self) -> dict[str, str]:
        h = {"X-Orah-Client": self.client}
        if self.run_id:
            h["X-Orah-Run"] = self.run_id
        return h

    def _request(self, method: str, path: str, *, json=None, timeout=httpx.USE_CLIENT_DEFAULT,
                 allow: tuple[int, ...] = ()):
        try:
            resp = self._http.request(
                method, path, json=json, headers=self._headers(), timeout=timeout
            )
        except httpx.TransportError as exc:
            raise OrahError(
                f"cannot reach orahd at {self.url} ({type(exc).__name__}: {exc}); "
                "is `orahd` running?"
            ) from None
        if resp.status_code >= 400 and resp.status_code not in allow:
            raise OrahError(f"orahd {method} {path} -> {resp.status_code}: {_detail(resp)}")
        return resp

    def _json(self, method: str, path: str, **kw):
        resp = self._request(method, path, **kw)
        try:
            return resp.json()
        except ValueError:
            raise OrahError(f"orahd {method} {path}: response is not JSON") from None

    def close(self) -> None:
        self._http.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _all_finite(x) -> bool:
    if isinstance(x, dict):
        return all(_all_finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_all_finite(v) for v in x)
    if isinstance(x, float):
        return math.isfinite(x)
    return True


def _detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:300]
    if isinstance(body, dict):
        if "error" in body:
            return f"{body.get('camera', '')}: {body['error']}".lstrip(": ")
        if "detail" in body:
            return str(body["detail"])
    return str(body)[:300]


class Robot(_Base):
    """Control the arm. Joints in degrees, gripper 0 (closed) to 100 (open), meters, radians."""

    def __init__(
        self,
        url: str | None = None,
        run_id: str | None = None,
        client: str | None = None,
        heartbeat_timeout_s: float | None = None,
    ):
        super().__init__(url, run_id, client, timeout=None)
        if heartbeat_timeout_s is None:
            cfg = _config_or_none()
            heartbeat_timeout_s = (
                cfg.daemon.heartbeat_timeout_s if cfg else DEFAULT_HEARTBEAT_TIMEOUT_S
            )
        self.heartbeat_timeout_s = heartbeat_timeout_s  # fallback; /health wins
        self._daemon_timeout: float | None = None

    # ---- reads ----

    def state(self) -> dict:
        """joints, ee_pose, moving, torque, stop_latched, stop_reason."""
        data = self._json("GET", "/state", timeout=10.0)
        if not isinstance(data, dict) or "joints" not in data or "ee_pose" not in data:
            raise OrahError(f"orahd /state: malformed response {str(data)[:200]}")
        return data

    def joints(self) -> dict[str, float]:
        return self.state()["joints"]

    def ee_pose(self) -> Pose:
        p = self.state()["ee_pose"]
        try:
            return Pose(tuple(p["xyz"]), tuple(p["rpy"]) if p["rpy"] is not None else None)
        except (KeyError, TypeError):
            raise OrahError(f"orahd /state: malformed ee_pose {str(p)[:200]}") from None

    # ---- moves (block until finished) ----

    def move_joints(self, *, speed: float = 1.0, **joints: float) -> MoveResult:
        return self._move("/move/joints", {"joints": joints, "speed_scale": speed})

    def move_to(
        self,
        x: float,
        y: float,
        z: float,
        roll: float | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        speed: float = 1.0,
    ) -> MoveResult:
        """Move the gripper to (x, y, z) meters. Orientation is optional: give all of
        roll, pitch, yaw, or none for position only."""
        rpy = (roll, pitch, yaw)
        if all(v is None for v in rpy):
            rpy_json = None
        elif any(v is None for v in rpy):
            raise ValueError("give all of roll, pitch, yaw, or none of them")
        else:
            rpy_json = [roll, pitch, yaw]
        return self._move(
            "/move/ee", {"xyz": [x, y, z], "rpy": rpy_json, "speed_scale": speed}
        )

    def move_delta(
        self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, speed: float = 1.0
    ) -> MoveResult:
        return self._move("/move/delta", {"dxyz": [dx, dy, dz], "speed_scale": speed})

    def gripper(self, opening: float) -> MoveResult:
        return self._move("/gripper", {"opening": opening})

    def open_gripper(self) -> MoveResult:
        return self.gripper(100.0)

    def close_gripper(self) -> MoveResult:
        return self.gripper(0.0)

    def home(self) -> MoveResult:
        return self._move("/home", None)

    # ---- runs ----

    def start_run(self, task: str, agent: str | None = None) -> str:
        """Open a logged run and send its id with every later request. Returns the run_id."""
        data = self._json("POST", "/runs", json={
            "task": task, "agent": agent or self.client, "client": self.client}, timeout=10.0)
        run_id = data.get("run_id") if isinstance(data, dict) else None
        if not isinstance(run_id, str) or not run_id:
            raise OrahError(f"orahd /runs: malformed response {str(data)[:200]}")
        self.run_id = run_id
        return run_id

    def end_run(self, verdict: dict) -> bool:
        """Close the open run with a verdict and stop sending its id.

        Returns True, or False when the run had already ended (orahd answers 409 and keeps the
        first verdict)."""
        if not self.run_id:
            raise OrahError("no open run; call start_run first")
        resp = self._request("POST", f"/runs/{self.run_id}/end", json={"verdict": verdict},
                             timeout=10.0, allow=(409,))
        self.run_id = None
        return resp.status_code != 409

    # ---- control ----

    def stop(self) -> None:
        """Halt and hold with torque on; latched until `resume()`."""
        self._request("POST", "/stop", timeout=10.0)

    def resume(self) -> None:
        """Clear the stop latch so moves are accepted again (operator clients only)."""
        if self.client in AGENT_CLIENTS:
            raise OrahError(OPERATOR_ONLY_RESUME)
        self._request("POST", "/resume", timeout=10.0)

    def relax(self) -> None:
        """Disable torque (the arm goes limp)."""
        self._request("POST", "/relax", timeout=10.0)

    # ---- internals ----

    def _health_timeout(self) -> float | None:
        """The daemon's heartbeat timeout from /health, None when unavailable."""
        try:
            t = self._json("GET", "/health", timeout=5.0).get("heartbeat_timeout_s")
        except (OrahError, AttributeError):
            return None
        return float(t) if isinstance(t, (int, float)) and t > 0 else None

    def _heartbeat_interval(self) -> float:
        if self._daemon_timeout is None:
            self._daemon_timeout = self._health_timeout() or self.heartbeat_timeout_s
        return min(self._daemon_timeout / 3, MAX_HEARTBEAT_INTERVAL_S)

    @contextmanager
    def _heartbeats(self):
        done = threading.Event()
        interval = self._heartbeat_interval()

        def beat():
            while not done.wait(interval):
                try:
                    self._request("POST", "/heartbeat", timeout=max(interval, 1.0))
                except OrahError:
                    pass  # the blocked move call surfaces a real outage itself

        t = threading.Thread(target=beat, name="orah-heartbeat", daemon=True)
        t.start()
        try:
            yield
        finally:
            done.set()
            t.join(2.0)

    def _move(self, path: str, body: dict | None) -> MoveResult:
        if body is not None and not _all_finite(body):
            return _record(MoveResult("rejected", "non-finite value (nan or inf) in move arguments"))
        with self._heartbeats():
            data = self._json("POST", path, json=body)
        try:
            return _record(MoveResult(
                status=data["status"],
                reason=data.get("reason", ""),
                final_joints=data.get("final_joints", {}),
                tip_xyz=data.get("tip_xyz"),
            ))
        except (KeyError, TypeError, AttributeError):
            raise OrahError(f"orahd {path}: malformed move result {str(data)[:200]}") from None


class Cameras(_Base):
    def __init__(
        self, url: str | None = None, run_id: str | None = None, client: str | None = None
    ):
        super().__init__(url, run_id, client, timeout=15.0)

    def names(self) -> list[str]:
        data = self._json("GET", "/cameras")
        try:
            return list(data["cameras"])
        except (KeyError, TypeError):
            raise OrahError(f"orahd /cameras: malformed response {str(data)[:200]}") from None

    def grab(self, name: str) -> np.ndarray:
        """One RGB frame (H, W, 3) uint8."""
        resp = self._request("GET", f"/cameras/{name}/frame")
        bgr = cv2.imdecode(np.frombuffer(resp.content, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OrahError(f"camera {name!r}: orahd returned an undecodable image")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def grab_all(self) -> dict[str, np.ndarray]:
        return {name: self.grab(name) for name in self.names()}
