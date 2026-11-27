"""`orah doctor`: verify a setup end to end without moving the arm."""

import contextlib
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from orah import paths
from orah.backends import CameraError, make_arm, make_camera
from orah.config import OrahConfig
from orah.kinematics import Kinematics, urdf_joint_limits
from orah.motion import controller_limits
from orah.safety import Envelope

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
PROBE_TIMEOUT_S = 3.0


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    warning: bool = False  # a failed warning check does not make `orah doctor` fail

    @property
    def status(self) -> str:
        if self.ok:
            return "ok"
        return "warn" if self.warning else "FAIL"


def _http_get(url: str, timeout: float) -> int:
    """Status code of a GET; raises on connection errors and timeouts."""
    return httpx.get(url, timeout=timeout).status_code


def _daemon_running(cfg: OrahConfig, http_get: Callable[[str, float], int]) -> bool:
    url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/health"
    try:
        return http_get(url, 0.5) == 200
    except Exception:  # noqa: BLE001 diagnostics report any failure
        return False


def calibration_file(cfg: OrahConfig) -> Path:
    """Where lerobot looks for this robot's calibration."""
    rc = cfg.robot
    if rc.calibration_dir is not None:
        return Path(rc.calibration_dir).expanduser() / f"{rc.robot_id}.json"
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

    return HF_LEROBOT_CALIBRATION / ROBOTS / "so_follower" / f"{rc.robot_id}.json"


def _check_port(cfg: OrahConfig) -> Check:
    if cfg.robot.backend == "fake":
        return Check("arm port exists", True, "fake backend, no port needed")
    port = cfg.robot.port
    return Check("arm port exists", Path(port).exists(), port if Path(port).exists() else f"{port} not found")


def _check_arm(cfg: OrahConfig, arm_factory, running: bool, http_get) -> Check:
    name = "arm connects"
    if running:
        url = f"http://{cfg.daemon.host}:{cfg.daemon.port}/health"
        return Check(name, True, f"orahd is running, answered {url} (port not opened)")
    arm = None
    try:
        arm = arm_factory(cfg.robot)
        arm.connect()  # holds the present pose with torque on; nothing here writes a goal
        joints = arm.read_joints()
        missing = [j for j in JOINTS if j not in joints]
        if missing:
            return Check(name, False, f"read is missing joints {missing}")
        return Check(name, True, "read 6 joints, arm not moved")
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        return Check(name, False, str(exc) or type(exc).__name__)
    finally:
        if arm is not None:
            with contextlib.suppress(Exception):
                arm.disconnect()


def _check_calibration(cfg: OrahConfig) -> Check:
    name = "calibration present"
    if cfg.robot.backend == "fake":
        return Check(name, True, "fake backend")
    try:
        path = calibration_file(cfg)
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        return Check(name, False, str(exc))
    if path.is_file():
        return Check(name, True, str(path))
    return Check(name, False, f"{path} not found; run `orah setup`")


def _check_camera(name: str, cfg: OrahConfig, camera_factory) -> Check:
    label = f"camera {name} grabs a frame"
    cam = None
    try:
        cam = camera_factory(name, cfg.cameras[name])
        cam.open()
        frame = cam.grab()
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            return Check(label, False, "grab returned no usable frame")
        return Check(label, True, f"{frame.shape[1]}x{frame.shape[0]}")
    except (CameraError, OSError, RuntimeError) as exc:
        return Check(label, False, str(exc))
    finally:
        if cam is not None:
            with contextlib.suppress(Exception):
                cam.close()


def _check_home(cfg: OrahConfig, arm_factory) -> Check:
    name = "home pose inside envelope"
    try:
        limits = controller_limits(arm_factory(cfg.robot))  # no connect needed
        if not limits:  # no calibration yet: URDF limits only
            limits = {**urdf_joint_limits(), "gripper": (0.0, 100.0)}
        env = Envelope(cfg.robot, Kinematics(), limits)
        worst, desc = env.violation(dict(cfg.robot.home))
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        return Check(name, False, str(exc))
    return Check(name, worst == 0.0, "ok" if worst == 0.0 else desc)


def _check_agent(name: str, cfg: OrahConfig, environ: Mapping[str, str], http_get) -> Check:
    agent = cfg.agents[name]
    if agent.kind == "api":
        label = f"agent {name}: {agent.key_env} set"
        ok = bool(environ.get(agent.key_env or ""))
        return Check(label, ok, "set" if ok else f"environment variable {agent.key_env} is empty or unset")
    label = f"agent {name}: endpoint reachable"
    try:
        http_get(agent.endpoint or "", PROBE_TIMEOUT_S)  # any HTTP answer means reachable
        return Check(label, True, agent.endpoint or "", warning=True)
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        return Check(label, False, f"{agent.endpoint}: {exc or type(exc).__name__}", warning=True)


def _check_library() -> Check:
    name = "library dir writable"
    path = paths.library_dir()
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path):
            pass
    except OSError as exc:
        return Check(name, False, f"{path}: {exc}")
    return Check(name, True, str(path))


def run_checks(
    cfg: OrahConfig,
    *,
    arm_factory: Callable = make_arm,
    camera_factory: Callable = make_camera,
    http_get: Callable[[str, float], int] = _http_get,
    environ: Mapping[str, str] | None = None,
) -> list[Check]:
    """Run every check. Backends, HTTP and the environment are injectable for tests."""
    environ = os.environ if environ is None else environ
    running = _daemon_running(cfg, http_get)
    checks = [
        Check("config valid", True, "loaded and validated"),
        _check_port(cfg),
        _check_arm(cfg, arm_factory, running, http_get),
        _check_calibration(cfg),
    ]
    checks += [_check_camera(n, cfg, camera_factory) for n in cfg.cameras]
    checks.append(_check_home(cfg, arm_factory))
    checks += [_check_agent(n, cfg, environ, http_get) for n in cfg.agents]
    checks.append(_check_library())
    return checks


def format_table(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    return "\n".join(f"{c.status:<5} {c.name:<{width}}  {c.detail}" for c in checks)


def failed(checks: list[Check]) -> bool:
    return any(not c.ok and not c.warning for c in checks)
