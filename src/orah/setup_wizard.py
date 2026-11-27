"""`orah setup`: pick the arm and cameras, confirm what they see, calibrate, write config.yaml."""

import contextlib
import glob
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import yaml

from orah import paths
from orah.backends import make_camera
from orah.config import CameraCfg, ConfigError, OrahConfig, load_config

Ask = Callable[[str, str | None], str]

ROTATIONS = (0, 90, 180, -90)
DEFAULT_WORKSPACE = {"x": (0.10, 0.40), "y": (-0.25, 0.25), "z": (0.0, 0.30)}
# folded pose from examples/config.example.yaml, inside the safety envelope
DEFAULT_HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -90.0,
    "elbow_flex": 90.0,
    "wrist_flex": 20.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}

CALIBRATION_INSTRUCTIONS = """\
Calibration is about to start. ORAH moves nothing: YOU move the arm by hand.
  1. Torque is off, so the arm is limp. Support it so it does not fall.
  2. Follow lerobot's prompts: first put every joint in the middle of its range
     and press Enter, then slowly move each joint through its FULL range
     (wrist_roll a full turn) and press Enter again.
  3. The result is saved as the calibration file for this robot id."""


def default_ask(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    answer = input(f"{prompt}{suffix}: ").strip()
    return answer or (default or "")


def list_serial_ports() -> list[tuple[str, str]]:
    from serial.tools import list_ports

    return [(p.device, p.description) for p in sorted(list_ports.comports(), key=lambda p: p.device)]


def list_cameras() -> list[str]:
    return sorted(glob.glob("/dev/v4l/by-id/*"))


def xdg_open(path: Path) -> None:
    subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def orahd_running() -> bool:
    """True when a daemon answers /health on the default address (it owns the serial port)."""
    import json

    import httpx

    try:
        r = httpx.get("http://127.0.0.1:8765/health", timeout=0.5)
        return bool(r.status_code == 403 or (r.status_code == 200 and json.loads(r.content).get("ok") is True))
    except Exception:  # noqa: BLE001 nothing listening is the normal case
        return False


def lerobot_calibrate(port: str, robot_id: str, calibration_dir: Path) -> None:
    """Interactive lerobot calibration of an SO-101 follower; only the user moves the arm."""
    from lerobot.robots.so_follower import SOFollower
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    robot = SOFollower(
        SOFollowerRobotConfig(port=port, id=robot_id, calibration_dir=calibration_dir, use_degrees=True)
    )
    robot.bus.connect()
    try:
        robot.bus.disable_torque()
        robot.calibrate()
    finally:
        robot.bus.disconnect()


def _pick(ask: Ask, say: Callable[[str], None], what: str, options: list[str], default: str | None = None) -> str:
    """Numbered choice; a typed path is accepted as is. Returns '' for blank without default."""
    for i, opt in enumerate(options, 1):
        say(f"  {i}) {opt}")
    answer = ask(f"{what} (number or path)", default)
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1].split("  ")[0]
    return answer


def _save_png(frame, path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {path}")


def _confirm_camera(name, device, ask, say, camera_factory, open_file, cache_dir) -> CameraCfg | None:
    """Show frames until the user accepts the rotation. None when the camera cannot be grabbed."""
    rotation = 0
    while True:
        cfg = CameraCfg(backend="opencv", device=device, rotation=rotation)
        cam = camera_factory(name, cfg)
        try:
            cam.open()
            frame = cam.grab()
        except Exception as exc:  # noqa: BLE001 diagnostics report any failure
            say(f"Camera {name} ({device}) failed: {exc}")
            return None
        finally:
            with contextlib.suppress(Exception):
                cam.close()
        path = cache_dir / f"setup-{name}.png"
        _save_png(frame, path)
        say(f"Saved a frame from {name} to {path} and opening it.")
        try:
            open_file(path)
        except Exception as exc:  # noqa: BLE001 diagnostics report any failure
            say(f"Could not open the viewer ({exc}); open {path} yourself.")
        if ask(f"Is the {name} image upright? (y/n)", "y").lower().startswith("y"):
            return cfg
        while True:
            answer = ask(f"Rotation for {name}, one of {list(ROTATIONS)}", str(rotation))
            try:
                if int(answer) in ROTATIONS:
                    rotation = int(answer)
                    break
            except ValueError:
                pass
            say(f"{answer!r} is not one of {list(ROTATIONS)}")


def _range(ask: Ask, axis: str, default: tuple[float, float]) -> tuple[float, float]:
    while True:
        raw = ask(f"Workspace {axis} range in meters (min,max)", f"{default[0]},{default[1]}")
        try:
            lo, hi = (float(v) for v in raw.split(","))
        except ValueError:
            continue
        if lo < hi:
            return (lo, hi)


def run(
    interactive: bool = True,
    *,
    config_path: Path | None = None,
    ask: Ask | None = None,
    say: Callable[[str], None] = print,
    serial_ports: Callable[[], list[tuple[str, str]]] = list_serial_ports,
    cameras: Callable[[], list[str]] = list_cameras,
    camera_factory: Callable = make_camera,
    open_file: Callable[[Path], None] = xdg_open,
    cache_dir: Path | None = None,
    calibrate: Callable[[str, str, Path], None] = lerobot_calibrate,
    daemon_running: Callable[[], bool] = orahd_running,
) -> Path:
    """Run the wizard and return the written config path.

    `interactive=False` accepts every default (and refuses to overwrite a config).
    """
    if ask is None:
        ask = default_ask if interactive else (lambda prompt, default=None: default or "")
    config_path = Path(config_path) if config_path is not None else paths.config_path()
    cache_dir = Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "orah"

    if config_path.exists() and ask(f"{config_path} exists. Overwrite? (y/n)", "n").lower() != "y":
        raise SystemExit(f"kept existing {config_path}")
    if daemon_running():
        raise SystemExit("orahd is running and owns the arm and cameras: stop it (`orah stop`, "
                         "then end the orahd process) before running setup")
    say("ORAH setup. Nothing moves the arm except the calibration you do by hand.")
    ports = serial_ports()
    say("Serial ports:" if ports else "No serial ports found; type the path of the follower arm.")
    port = _pick(ask, say, "Which is the follower arm", [f"{d}  {desc}" for d, desc in ports],
                 ports[0][0] if ports else None)
    if not port:
        raise SystemExit("no follower port given")
    robot_id = ask("Robot id (names the calibration file)", "my_so101")
    calibration_dir = paths.data_dir() / "calibration"

    devices = cameras()
    say("Cameras:" if devices else "No cameras under /dev/v4l/by-id; type device paths.")
    cam_cfgs: dict[str, CameraCfg] = {}
    for name in ("wrist", "overview"):
        device = _pick(ask, say, f"Which is the {name} camera (blank to skip)", devices, "")
        if not device:
            continue
        cfg = _confirm_camera(name, device, ask, say, camera_factory, open_file, cache_dir)
        if cfg is not None:
            cam_cfgs[name] = cfg
    if not cam_cfgs:
        say("Warning: no working camera configured; add one to the config before `orah run`.")

    target = calibration_dir / f"{robot_id}.json"
    choice = ask("Calibration: (i)mport a lerobot file, (c)alibrate now, (s)kip", "s").lower()
    if choice[:1] in ("i", "c") and target.exists() and ask(
        f"Replace the existing calibration {target}? (y/n)", "n"
    ).lower() != "y":
        say(f"Keeping the existing calibration {target}")
    elif choice.startswith("i"):
        src = Path(ask("Path of the lerobot calibration .json", None)).expanduser()
        if not src.is_file():
            raise SystemExit(f"calibration file not found: {src}")
        calibration_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        say(f"Copied calibration to {target}")
    elif choice.startswith("c"):
        say(CALIBRATION_INSTRUCTIONS)
        ask("Press Enter when you are holding the arm and ready", "")
        calibrate(port, robot_id, calibration_dir)

    say("Workspace box: the volume the gripper tip may enter, in the robot base frame "
        "(x forward, y left, z up).")
    workspace = {a: _range(ask, a, DEFAULT_WORKSPACE[a]) for a in "xyz"}
    model = ask("Anthropic model id for the default agent", "claude-sonnet-4-5")

    raw = {
        "agents": {"claude": {"kind": "api", "provider": "anthropic", "model": model,
                              "key_env": "ANTHROPIC_API_KEY"}},
        "default_agent": "claude",
        "robot": {
            "backend": "lerobot",
            "port": port,
            "robot_id": robot_id,
            "calibration_dir": str(calibration_dir),
            "workspace": {a: list(v) for a, v in workspace.items()},
            "home": DEFAULT_HOME,
        },
        "cameras": {n: c.model_dump(mode="json", exclude_defaults=True) | {"backend": "opencv"}
                    for n, c in cam_cfgs.items()},
    }
    OrahConfig.model_validate(raw)  # never write a config that does not load

    config_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_path.with_name(f".{config_path.name}.tmp")
    try:
        tmp.write_text(yaml.safe_dump(raw, sort_keys=False))
        load_config(tmp)  # exactly what every later command will do
        os.replace(tmp, config_path)
    except ConfigError as exc:
        raise SystemExit(f"generated config is invalid, nothing written: {exc}") from None
    finally:
        tmp.unlink(missing_ok=True)
    say(f"Wrote {config_path}. Next: set ANTHROPIC_API_KEY, then run `orah doctor`.")
    return config_path
