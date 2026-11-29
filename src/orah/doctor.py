"""`orah doctor`: verify a setup end to end without moving the arm."""

import contextlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from orah import paths
from orah.backends import make_arm, make_camera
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


@dataclass
class HttpResult:
    status: int
    body: bytes = b""


def _http_get(url: str, timeout: float) -> HttpResult:
    """A GET; raises on connection errors and timeouts, returns any HTTP answer."""
    r = httpx.get(url, timeout=timeout)
    return HttpResult(r.status_code, r.content)


@dataclass
class Daemon:
    """What GET /health on the configured host and port said."""

    state: str  # "up" (ok true), "refused" (orahd answered with an error), "bad", "absent"
    detail: str
    base: str

    @property
    def present(self) -> bool:
        return self.state != "absent"


def _json(body: bytes) -> dict:
    try:
        out = json.loads(body)
    except ValueError:
        return {}
    return out if isinstance(out, dict) else {}


def _probe_daemon(cfg: OrahConfig, http_get: Callable[[str, float], HttpResult]) -> Daemon:
    base = f"http://{cfg.daemon.host}:{cfg.daemon.port}"
    try:
        r = http_get(f"{base}/health", 0.5)
    except Exception:  # noqa: BLE001 nothing listening is the normal case
        return Daemon("absent", "", base)
    data = _json(r.body)
    if r.status == 200 and data.get("ok") is True:
        return Daemon("up", f"orahd is running, answered {base}/health", base)
    if r.status == 200 and "ok" in data:
        return Daemon("bad", f"orahd answered {base}/health with ok={data['ok']!r}", base)
    if r.status == 403 and "detail" in data:  # orahd's own refusal (Origin or Host check)
        return Daemon("refused", f"orahd answered 403: {data['detail']}", base)
    return Daemon("absent", "", base)  # something else on that port: not our daemon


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


def _check_arm(cfg: OrahConfig, arm_factory, daemon: Daemon) -> Check:
    name = "arm connects"
    if daemon.state == "up":
        return Check(name, True, f"{daemon.detail} (port not opened)")
    if daemon.present:  # the daemon owns the port even when it refuses us
        return Check(name, False, f"{daemon.detail} (port not opened)", warning=daemon.state == "refused")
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


def _check_cameras_via_daemon(cfg: OrahConfig, daemon: Daemon, http_get) -> list[Check]:
    """With orahd up it owns the devices: ask it instead of opening them."""
    labels = {n: f"camera {n} grabs a frame" for n in cfg.cameras}
    if daemon.state != "up":
        return [Check(label, False, f"not checked, {daemon.detail}", warning=daemon.state == "refused")
                for label in labels.values()]
    try:
        r = http_get(f"{daemon.base}/cameras", 3.0)
        known = _json(r.body).get("cameras", []) if r.status == 200 else None
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        return [Check(label, False, f"daemon /cameras failed: {exc}") for label in labels.values()]
    if known is None:
        return [Check(label, False, f"daemon /cameras answered {r.status}") for label in labels.values()]
    out = []
    for name, label in labels.items():
        if name not in known:
            out.append(Check(label, False, f"orahd does not serve camera {name!r} (has {known})"))
            continue
        try:
            r = http_get(f"{daemon.base}/cameras/{name}/frame", 10.0)
        except Exception as exc:  # noqa: BLE001 diagnostics report any failure
            out.append(Check(label, False, f"via orahd: {exc}"))
            continue
        if r.status == 200 and r.body:
            out.append(Check(label, True, "via orahd"))
        else:
            out.append(Check(label, False, f"via orahd: {_json(r.body).get('error') or r.status}"))
    return out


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
    except Exception as exc:  # noqa: BLE001 any driver failure is a failed check
        return Check(label, False, str(exc) or type(exc).__name__)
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


def _model_ids(body: bytes) -> list[str] | None:
    """The ids in an OpenAI style GET /models answer, or None if it is not one."""
    data = _json(body).get("data")
    if not isinstance(data, list):
        return None
    return [str(m["id"]) for m in data if isinstance(m, dict) and "id" in m]


def _check_agent(name: str, cfg: OrahConfig, environ: Mapping[str, str], http_get) -> list[Check]:
    agent = cfg.agents[name]
    if agent.kind == "api":
        label = f"agent {name}: {agent.key_env} set"
        ok = bool(environ.get(agent.key_env or ""))
        # a model that is not the default only matters if you pick it, so a missing key warns
        return [Check(label, ok, "set" if ok else f"environment variable {agent.key_env} is empty "
                      "or unset; add it to .env (see .env.example) or export it",
                      warning=name != cfg.default_agent)]
    full = f"run `orah model check {name}` for the full test"
    url = f"{(agent.endpoint or '').rstrip('/')}/models"
    try:
        r = http_get(url, PROBE_TIMEOUT_S)  # any HTTP answer means reachable
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        return [Check(f"agent {name}: endpoint reachable", False,
                      f"{agent.endpoint}: {exc or type(exc).__name__}; start the server, then {full}",
                      warning=True)]
    checks = [Check(f"agent {name}: endpoint reachable", True, agent.endpoint or "", warning=True)]
    label = f"agent {name}: model listed"
    ids = _model_ids(r.body) if r.status == 200 else None
    if ids is None:
        checks.append(Check(label, False, f"{url} answered {r.status} without a model list; {full}",
                            warning=True))
    elif agent.model in ids:
        checks.append(Check(label, True, f"{agent.model}; {full}", warning=True))
    else:
        checks.append(Check(label, False, f"{agent.model} not served; the server has: "
                            f"{', '.join(ids) or 'no models'}", warning=True))
    return checks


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
    http_get: Callable[[str, float], HttpResult] = _http_get,
    environ: Mapping[str, str] | None = None,
) -> list[Check]:
    """Run every check. Backends, HTTP and the environment are injectable for tests."""
    environ = os.environ if environ is None else environ
    daemon = _probe_daemon(cfg, http_get)
    checks = [
        Check("config valid", True, "loaded and validated"),
        _check_port(cfg),
        _check_arm(cfg, arm_factory, daemon),
        _check_calibration(cfg),
    ]
    if daemon.present:
        checks += _check_cameras_via_daemon(cfg, daemon, http_get)
    else:
        checks += [_check_camera(n, cfg, camera_factory) for n in cfg.cameras]
    checks.append(_check_home(cfg, arm_factory))
    for n in cfg.agents:
        checks += _check_agent(n, cfg, environ, http_get)
    checks.append(_check_library())
    return checks


def format_table(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    return "\n".join(f"{c.status:<5} {c.name:<{width}}  {c.detail}" for c in checks)


def failed(checks: list[Check]) -> bool:
    return any(not c.ok and not c.warning for c in checks)
