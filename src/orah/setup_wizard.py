"""`orah setup`: pick the arm and cameras, confirm what they see, calibrate, write config.yaml."""

import contextlib
import datetime
import os
import re
import shutil
import subprocess
import textwrap
from collections.abc import Callable
from pathlib import Path

import yaml

from orah import paths
from orah.backends import make_camera
from orah.config import AgentCfg, CameraCfg, ConfigError, OrahConfig, load_config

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


_METADATA_NODE = re.compile(r"-video-index[1-9]\d*$")


def list_cameras(by_id: Path = Path("/dev/v4l/by-id"),
                 sysfs: Path = Path("/sys/class/video4linux")) -> list[tuple[str, str]]:
    """(by-id path, readable label) for each capture node, e.g. "Arducam USB Camera (USB port 1-2)".

    A UVC camera exposes a capture node (video-index0) and a metadata node (index1); only the
    capture node gives images. The label comes from sysfs, so the user sees a product name and
    the USB port it is plugged into, not a device path.
    """
    out = []
    for link in sorted(Path(by_id).glob("*")):
        if _METADATA_NODE.search(link.name):
            continue
        node = Path(os.path.realpath(link)).name  # videoN
        label = link.name
        with contextlib.suppress(OSError):
            name = (Path(sysfs) / node / "name").read_text().strip()
            usb = Path(os.path.realpath(Path(sysfs) / node / "device")).name.split(":")[0]
            label = f"{name} (USB port {usb})" if usb else name
        out.append((str(link), label))
    return out


def lerobot_calibration_root() -> Path:
    """lerobot's calibration directory: its own constant when installed, else the same rule."""
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

        return Path(HF_LEROBOT_CALIBRATION)
    except ImportError:
        pass
    if os.getenv("HF_LEROBOT_CALIBRATION"):
        return Path(os.environ["HF_LEROBOT_CALIBRATION"]).expanduser()
    if os.getenv("HF_LEROBOT_HOME"):
        return Path(os.environ["HF_LEROBOT_HOME"]).expanduser() / "calibration"
    hf_home = os.getenv("HF_HOME") or Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    return Path(hf_home).expanduser() / "lerobot" / "calibration"


def lerobot_calibration_files() -> list[Path]:
    """SO-101 follower calibrations lerobot saved (so101_follower is the older robot name)."""
    root = lerobot_calibration_root() / "robots"
    return sorted(p for d in ("so_follower", "so101_follower") for p in (root / d).glob("*.json"))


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


DEFAULT_LOCAL_URL = "http://localhost:8000/v1"


def fetch_model_ids(base_url: str) -> list[str]:
    """The model ids an OpenAI compatible server lists at GET {base_url}/models."""
    import httpx

    r = httpx.get(f"{base_url.rstrip('/')}/models", timeout=5.0)
    r.raise_for_status()
    return [str(m["id"]) for m in r.json().get("data", [])]


def run_model_check(name: str, cfg: AgentCfg) -> bool:
    from orah import model_check

    results = model_check.run_checks(name, cfg)
    print(model_check.format_results(results))
    return all(r.ok for r in results)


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


TILE = (640, 480)  # contact sheet tile, width x height
SHEET_COLUMNS = 3


def _text(img, text: str, org: tuple[int, int], scale: float, thickness: int) -> None:
    """White text with a black outline, readable on any image."""
    import cv2

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, text, org, font, scale, (0, 0, 0), thickness + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _label_band(img, label: str) -> None:
    """Burn the camera label into a dark band along the bottom of an RGB image (in place)."""
    h = img.shape[0]
    img[h - 40:] = (img[h - 40:] * 0.3).astype(img.dtype)
    _text(img, label[:60], (12, h - 12), 0.8, 2)


def _tile(number: int, label: str, frame, reason: str | None):
    import cv2
    import numpy as np

    w, h = TILE
    if frame is None:
        tile = np.full((h, w, 3), 128, np.uint8)
        for i, line in enumerate(textwrap.wrap(f"no image: {reason}", 36)[:4]):
            _text(tile, line, (30, 190 + 40 * i), 0.9, 2)
    else:
        tile = cv2.resize(np.ascontiguousarray(frame), (w, h), interpolation=cv2.INTER_AREA)
    _text(tile, str(number), (20, 120), 4.0, 8)
    _label_band(tile, label)
    return tile


def contact_sheet(shots: list[tuple[str, object, str | None]]):
    """One RGB image of every camera: (label, frame or None, failure reason) per tile,
    numbered 1, 2, 3... in order, SHEET_COLUMNS per row."""
    import numpy as np

    tiles = [_tile(i, label, frame, reason) for i, (label, frame, reason) in enumerate(shots, 1)]
    cols = min(len(tiles), SHEET_COLUMNS)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    return np.vstack(rows)


def _save_png(frame, path: Path) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {path}")


def _show(path: Path, frame, say, open_file) -> None:
    _save_png(frame, path)
    try:
        open_file(path)
    except Exception as exc:  # noqa: BLE001 diagnostics report any failure
        say(f"Could not open the viewer ({exc}); open {path} yourself.")


def _grab_one(name: str, cfg: CameraCfg, camera_factory):
    cam = camera_factory(name, cfg)
    try:
        cam.open()
        return cam.grab()
    finally:
        with contextlib.suppress(Exception):
            cam.close()


def _camera_sheet(cams, say, camera_factory, open_file, cache_dir) -> None:
    say("Taking one picture from every camera (a few seconds each)...")
    shots = []
    for i, (device, label) in enumerate(cams, 1):
        try:
            shots.append((label, _grab_one(f"camera{i}", CameraCfg(backend="opencv", device=device),
                                           camera_factory), None))
        except Exception as exc:  # noqa: BLE001 the tile shows why
            shots.append((label, None, str(exc)))
    path = cache_dir / "setup-cameras.png"
    say(f"Opening {path}: every camera with a number. Pick each camera by what it shows.")
    _show(path, contact_sheet(shots), say, open_file)


def _pick_cameras(cams, ask, say, camera_factory, open_file, cache_dir) -> dict[str, str]:
    """{role: device} chosen by number from the contact sheet; 'r' retakes it."""
    if not cams:
        say("No cameras found under /dev/v4l/by-id. Plug them in, or type a device path.")
    roles = (("wrist", "Which number is the wrist camera (on the gripper)?"),
             ("overview", "Which number is the overview camera (sees the table)?"))
    while True:
        if cams:
            _camera_sheet(cams, say, camera_factory, open_file, cache_dir)
        chosen: dict[str, str] = {}
        retake = False
        for role, question in roles:
            while True:
                hint = " r = retake the pictures," if cams else ""
                answer = ask(f"{question}{hint} blank = skip", "")
                if answer.lower() == "r" and cams:
                    retake = True
                    break
                if answer.isdigit():
                    if 1 <= int(answer) <= len(cams):
                        chosen[role] = cams[int(answer) - 1][0]
                        break
                    say(f"{answer} is not a number on the picture.")
                    continue
                if answer:
                    chosen[role] = answer
                break
            if retake:
                break
        if not retake:
            return chosen


ROTATION_RULES = {
    "wrist": ("jaws at bottom", "Rotate until the gripper jaws are at the bottom of the image."),
    "overview": ("base at bottom",
                 ("Rotate until the robot's base is at the bottom of the image and the arm reaches up "
                  "into it (image up = robot forward). The agent reads directions from the picture, "
                  "so a fixed layout helps it.")),
}


def _confirm_camera(name, device, ask, say, camera_factory, open_file, cache_dir,
                    rotation: int = 0) -> CameraCfg | None:
    """Show frames until the user accepts the rotation. None when the camera cannot be grabbed."""
    hint, rule = ROTATION_RULES.get(name, ("", f"Rotate the {name} image the way you want it."))
    while True:
        cfg = CameraCfg(backend="opencv", device=device, rotation=rotation)
        try:
            frame = _grab_one(name, cfg, camera_factory)
        except Exception as exc:  # noqa: BLE001 diagnostics report any failure
            say(f"Camera {name} ({device}) failed, skipping it: {exc}")
            return None
        frame = frame.copy()
        if hint:
            _text(frame, hint, (12, 36), 0.9, 2)
        _label_band(frame, f"{name} camera, rotation {rotation}")
        path = cache_dir / f"setup-{name}.png"
        say(f"Opening {path}: the {name} camera as ORAH will see it. {rule}")
        _show(path, frame, say, open_file)
        if ask(f"{name.capitalize()} camera: Does it look like that? (y/n)", "y").lower().startswith("y"):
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


def _detect_port(ask, say, serial_ports) -> str | None:
    """The port that appears when the arm is plugged back in (like lerobot-find-port)."""
    ask("Unplug the arm's USB cable and press Enter", "")
    unplugged = {d for d, _ in serial_ports()}
    ask("Plug it back in, wait a second, and press Enter", "")
    appeared = sorted({d for d, _ in serial_ports()} - unplugged)
    if len(appeared) == 1:
        say(f"Found the arm on {appeared[0]}.")
        return appeared[0]
    say("Detect failed: no new port appeared." if not appeared
        else f"Detect failed: several new ports appeared ({', '.join(appeared)}).")
    return None


def _pick_port(ask, say, serial_ports) -> str:
    while True:
        ports = serial_ports()
        if ports:
            say("USB serial ports (the arm usually shows as ttyACM):")
            for i, (dev, desc) in enumerate(ports, 1):
                say(f"  {i}) {dev}  {desc}")
        else:
            say("No USB serial ports found: is the arm plugged in and powered?")
        answer = ask("Which number is the arm's USB port? d = detect it by unplugging, or type a path",
                     "1" if ports else None)
        if answer.lower() == "d":
            port = _detect_port(ask, say, serial_ports)
            if port:
                return port
            say("Check the cable, then try d again or pick a number.")
            continue
        if answer.isdigit() and 1 <= int(answer) <= len(ports):
            return ports[int(answer) - 1][0]
        if answer and not answer.isdigit():
            return answer
        if not answer:
            raise SystemExit("no arm port given")
        say(f"{answer} is not in the list.")


def _range(ask: Ask, axis: str, default: tuple[float, float]) -> tuple[float, float]:
    while True:
        raw = ask(f"Workspace {axis} range in meters (min,max)", f"{default[0]},{default[1]}")
        try:
            lo, hi = (float(v) for v in raw.split(","))
        except ValueError:
            continue
        if lo < hi:
            return (lo, hi)


class _Back(Exception):
    """The user typed b: return to the previous step."""


def _step_ask(ask: Ask, earlier: dict[str, str], now: dict[str, str]) -> Ask:
    """ask() for one step: b goes back, and the step's earlier answers become the defaults."""

    def step_ask(prompt: str, default: str | None = None) -> str:
        answer = ask(prompt, earlier.get(prompt, default))
        if answer.strip().lower() == "b":
            raise _Back
        now[prompt] = answer
        return answer

    return step_ask


def _summary(s: dict) -> str:
    cams = ", ".join(f"{n} {c.device} (rotation {c.rotation})" for n, c in s["cams"].items()) or "none"
    ws = ", ".join(f"{a} {lo},{hi}" for a, (lo, hi) in s["workspace"].items())
    return "\n".join(["Your answers:",
                      f"  arm port     {s['port']}",
                      f"  cameras      {cams}",
                      f"  calibration  {s['calibration_note']}",
                      f"  robot id     {s['robot_id']}",
                      f"  workspace    {ws}",
                      f"  model        {s['model_note']}"])


def run(
    interactive: bool = True,
    *,
    config_path: Path | None = None,
    ask: Ask | None = None,
    say: Callable[[str], None] = print,
    serial_ports: Callable[[], list[tuple[str, str]]] = list_serial_ports,
    cameras: Callable[[], list[tuple[str, str]]] = list_cameras,
    camera_factory: Callable = make_camera,
    open_file: Callable[[Path], None] = xdg_open,
    cache_dir: Path | None = None,
    calibrate: Callable[[str, str, Path], None] = lerobot_calibrate,
    daemon_running: Callable[[], bool] = orahd_running,
    calibrations: Callable[[], list[Path]] = lerobot_calibration_files,
    list_models: Callable[[str], list[str]] = fetch_model_ids,
    check_model: Callable[[str, AgentCfg], bool] = run_model_check,
) -> Path:
    """Run the wizard and return the written config path.

    The questions are ordered steps; `b` at any prompt returns to the previous step. Nothing is
    written or copied until the final yes (a hand calibration is the exception: it runs when chosen).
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
    say("ORAH setup. Nothing moves the arm except the calibration you do by hand. "
        "Type b at any prompt to go back.")
    calibration_dir = paths.data_dir() / "calibration"
    s: dict = {}

    def port_step(ask):
        s["port"] = _pick_port(ask, say, serial_ports)

    def cameras_step(ask):
        earlier = s.get("cams", {})
        cam_cfgs: dict[str, CameraCfg] = {}
        for name, device in _pick_cameras(cameras(), ask, say, camera_factory, open_file, cache_dir).items():
            prev = earlier.get(name)
            rotation = prev.rotation if prev is not None and prev.device == device else 0
            cfg = _confirm_camera(name, device, ask, say, camera_factory, open_file, cache_dir, rotation)
            if cfg is not None:
                cam_cfgs[name] = cfg
        if not cam_cfgs:
            say("Warning: no working camera configured; add one to the config before `orah run`.")
        s["cams"] = cam_cfgs

    def calibration_step(ask):
        found = calibrations()
        if found:
            say("lerobot calibration files found on this computer:")
            for i, f in enumerate(found, 1):
                day = datetime.date.fromtimestamp(f.stat().st_mtime).isoformat()
                say(f"  {i}) {f.stem}  (saved {day}, {f})")
        else:
            say(f"No lerobot calibration files found under {lerobot_calibration_root()}.")
        choice = ask("Calibration: tells ORAH where each joint's range is. "
                     + ("Number of a file above, " if found else "")
                     + "(c)alibrate now by hand, (s)kip, or a path to a lerobot .json", "s")
        src: Path | None = None
        if choice.isdigit() and 1 <= int(choice) <= len(found):
            src = found[int(choice) - 1]
            robot_id = src.stem
            say(f"Robot id is {robot_id}, from the file name.")
        elif choice.lower() in ("c", "s", ""):
            robot_id = ask("Robot id: a name for this arm, it names the calibration file", "my_so101")
        else:
            src = Path(choice).expanduser()
            if not src.is_file():
                raise SystemExit(f"calibration file not found: {src}")
            robot_id = ask("Robot id: a name for this arm, it names the calibration file", src.stem)

        target = calibration_dir / f"{robot_id}.json"
        s["robot_id"], s["copy_from"] = robot_id, None
        note = f"none yet (calibrate later as {target})"
        if (src is not None or choice.lower() == "c") and target.exists() and ask(
            f"Replace the existing calibration {target}? (y/n)", "n"
        ).lower() != "y":
            note = f"keep the existing {target}"
        elif src is not None:
            s["copy_from"] = src
            note = f"copy {src} to {target}"
        elif choice.lower() == "c":
            say(CALIBRATION_INSTRUCTIONS)
            say("This runs now, before the summary: going back later does not undo it.")
            ask("Press Enter when you are holding the arm and ready", "")
            calibrate(s["port"], robot_id, calibration_dir)
            note = f"calibrated by hand, saved as {target}"
        elif target.exists():
            note = f"existing {target}"
        s["calibration_note"] = note

    def workspace_step(ask):
        say("Workspace box: the volume the gripper tip may enter, in the robot base frame "
            "(x forward, y left, z up).")
        s["workspace"] = {a: _range(ask, a, DEFAULT_WORKSPACE[a]) for a in "xyz"}

    def source_step(ask):
        while True:
            answer = ask("Model: (a) Anthropic API or (l) local endpoint (any OpenAI compatible "
                         "server, see recipes/README.md)", "a").strip().lower()
            if answer in ("a", "l"):
                s["source"] = answer
                return
            say("Type a or l.")

    def model_step(ask):
        if s["source"] == "a":
            model = ask("Anthropic model the agent uses (Enter keeps the default)", "claude-sonnet-4-5")
            s["agent_name"], s["model_note"] = "claude", f"{model} (Anthropic API)"
            s["agent"] = {"kind": "api", "provider": "anthropic", "model": model,
                          "key_env": "ANTHROPIC_API_KEY"}
            return
        url = ask("Base URL of the server (OpenAI compatible, ends in /v1)", DEFAULT_LOCAL_URL).strip()
        try:
            ids = list_models(url)
        except Exception as exc:  # noqa: BLE001 the user can still type the id
            say(f"Could not list the models at {url.rstrip('/')}/models: {exc}")
            ids = []
        if ids:
            say("Models the server lists:")
            for i, model_id in enumerate(ids, 1):
                say(f"  {i}) {model_id}")
            while True:
                choice = ask("Number of the model the agent uses", "1").strip()
                if choice.isdigit() and 1 <= int(choice) <= len(ids):
                    model = ids[int(choice) - 1]
                    break
                say(f"Type a number from 1 to {len(ids)}.")
        else:
            model = ""
            while not model:
                model = ask("Model id the server serves (type it, or b to go back)", None).strip()
        s["agent_name"], s["model_note"] = "local", f"{model} at {url} (local)"
        s["agent"] = {"kind": "local", "provider": "openai_compat", "model": model, "endpoint": url}

    def confirm_step(ask):
        while True:
            say(_summary(s))
            answer = ask("Write this config? (y / b to go back)", "y").strip().lower()
            if answer == "y":
                return
            if answer == "n":
                raise SystemExit("nothing written")
            say("Type y to write it, or b to go back.")

    steps = [port_step, cameras_step, calibration_step, workspace_step, source_step, model_step,
             confirm_step]
    answers: list[dict[str, str]] = [{} for _ in steps]
    i = 0
    while i < len(steps):
        now: dict[str, str] = {}
        try:
            steps[i](_step_ask(ask, answers[i], now))
        except _Back:
            if i == 0:
                say("There is nothing before this step.")
            i = max(i - 1, 0)
            continue
        answers[i] = now
        i += 1

    raw = {
        "agents": {s["agent_name"]: s["agent"]},
        "default_agent": s["agent_name"],
        "robot": {
            "backend": "lerobot",
            "port": s["port"],
            "robot_id": s["robot_id"],
            "calibration_dir": str(calibration_dir),
            "workspace": {a: list(v) for a, v in s["workspace"].items()},
            "home": DEFAULT_HOME,
        },
        "cameras": {n: c.model_dump(mode="json", exclude_defaults=True) | {"backend": "opencv"}
                    for n, c in s["cams"].items()},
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
    if s["copy_from"] is not None:
        target = calibration_dir / f"{s['robot_id']}.json"
        calibration_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(s["copy_from"], target)
        say(f"Copied calibration to {target}")
    if s["source"] == "l":
        say(f"Wrote {config_path}.")
        if ask("Run `orah model check local` now (lists models, chats, calls a tool, reads an "
               "image)? (y/n)", "y").strip().lower() == "y":
            check_model("local", AgentCfg(**s["agent"]))
        say("Next: run `orah doctor`.")
    else:
        say(f"Wrote {config_path}. Next: set ANTHROPIC_API_KEY, then run `orah doctor`.")
    return config_path
