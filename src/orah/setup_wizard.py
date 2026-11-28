"""`orah setup`: pick the arm and cameras, confirm what they see, calibrate, write config.yaml."""

import contextlib
import datetime
import functools
import itertools
import math
import os
import re
import shutil
import subprocess
import textwrap
from collections.abc import Callable
from pathlib import Path

import yaml

from orah import paths, so101
from orah.backends import make_camera
from orah.config import AgentCfg, CameraCfg, ConfigError, OrahConfig, load_config

Ask = Callable[[str, str | None], str]

ROTATIONS = (0, 90, 180, -90)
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


@contextlib.contextmanager
def lerobot_joint_reader(port: str, calibration_file: Path):
    """Yield read(): the joints in degrees, torque off, read with this calibration file.

    Setup owns the port (orahd is not running); the arm stays limp so the user moves it.
    """
    from lerobot.robots.so_follower import SOFollower
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    robot = SOFollower(SOFollowerRobotConfig(
        port=port, id=calibration_file.stem, calibration_dir=calibration_file.parent,
        use_degrees=True, cameras={}))
    if not robot.calibration:
        raise ConnectionError(f"could not load the calibration {calibration_file}")
    robot.bus.connect()
    try:
        robot.bus.disable_torque()
        yield lambda: {k: float(v) for k, v in robot.bus.sync_read("Present_Position").items()}
    finally:
        robot.bus.disconnect(disable_torque=True)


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
    "overview": ("whole workspace visible",
                 ("Make sure the robot and the whole table area it works on are well visible, "
                  "and rotate until the image looks upright to you.")),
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


# --- workspace: a sector around the base's turning axis ----------------------------------

WS_FIELDS = ("radius", "angle", "z")
_SCALE = {"cm": 100.0, "deg": 1.0}  # typed unit per stored unit (metres or degrees)


def _num(v: float) -> str:
    return f"{round(v, 1):g}"


def _typed(field: str, v: float) -> str:
    return _num(v * _SCALE[so101.WORKSPACE_QUESTIONS[field][1]])


def _range_text(field: str, lohi: tuple[float, float]) -> str:
    return f"{_typed(field, lohi[0])},{_typed(field, lohi[1])}"


def _ws_text(ws: dict) -> str:
    (r0, r1), (a0, a1), (z0, z1) = (ws[f] for f in WS_FIELDS)
    return (f"{_typed('radius', r0)} to {_typed('radius', r1)} cm from the turning axis, "
            f"turn {_num(a0)} to {_num(a1)} deg, {_typed('z', z0)} to {_typed('z', z1)} cm above "
            "the table")


def _parse_range(field: str, raw: str) -> tuple[float, float]:
    """(lo, hi) in stored units from a typed answer, or ValueError naming the problem."""
    unit = so101.WORKSPACE_QUESTIONS[field][1]
    parts = [float(v) for v in raw.replace(" ", "").split(",") if v]
    if field == "angle" and len(parts) == 1:
        parts = [-abs(parts[0]), abs(parts[0])]
    if len(parts) != 2:
        raise ValueError(f"type two numbers in {unit}, like {'-60,60' if unit == 'deg' else '10,30'}")
    lo, hi = parts
    if lo >= hi:
        raise ValueError(f"the first number must be smaller than the second, got {raw}")
    if field == "angle" and not (-180 <= lo and hi <= 180):
        raise ValueError("the turn must lie within -180 and 180 degrees")
    if field == "radius" and lo < 0:
        raise ValueError("the distance cannot be negative")
    scale = _SCALE[unit]
    return (round(lo / scale, 4), round(hi / scale, 4))


def _ask_range(ask: Ask, say, field: str, current: tuple[float, float]) -> tuple[float, float]:
    while True:
        raw = ask(so101.WORKSPACE_QUESTIONS[field][0], _range_text(field, current))
        try:
            return _parse_range(field, raw)
        except ValueError as exc:
            say(f"{str(exc)[:1].upper()}{str(exc)[1:]}.")


@functools.cache
def _kinematics():
    from orah.kinematics import Kinematics

    return Kinematics()


@functools.cache
def _arm_geometry() -> dict[str, float]:
    """Shoulder lift axis (x, z) and the reach at full extension, from FK of the URDF."""
    from orah.kinematics import SHOULDER_LIFT_FRAME

    kin = _kinematics()
    zero = dict.fromkeys(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
                          "wrist_roll"), 0.0)
    lift = kin.frame_xyz(zero, SHOULDER_LIFT_FRAME)
    pts = kin.fk_points(zero)
    chain = [lift, pts["elbow"], pts["wrist"], pts["gripper_tip"]]
    reach = sum(math.hypot(b[0] - a[0], b[2] - a[2]) for a, b in itertools.pairwise(chain))
    return {"lift_x": float(lift[0]), "lift_z": float(lift[2]), "reach": float(reach)}


def _polar(xyz) -> tuple[float, float, float]:
    """(radius m, angle deg, z m) of a base frame point around the turning axis."""
    dx, y = xyz[0] - so101.PAN_AXIS_X_M, xyz[1]
    return math.hypot(dx, y), math.degrees(math.atan2(y, dx)), float(xyz[2])


def _outward(lo: float, hi: float, step: float) -> tuple[float, float]:
    return (round(math.floor(round(lo / step, 3)) * step, 4),
            round(math.ceil(round(hi / step, 3)) * step, 4))


def _sector_from_points(points: list) -> dict:
    polar = [_polar(p) for p in points]
    rs = [p[0] for p in polar]
    angles = [p[1] for p in polar if p[0] > 0.01] or [0.0]  # no direction on the axis itself
    zs = [p[2] for p in polar]
    z0, z1 = _outward(max(min(zs), 0.0), max(max(zs), 0.0), 0.01)
    return {"radius": _outward(min(rs), max(rs), 0.01),
            "angle": _outward(min(angles), max(angles), 1.0), "z": (z0, z1)}


TEACH_INSTRUCTIONS = """Teach the workspace by hand. Torque is off, so the arm is limp: support it.
Move the gripper tip to the edges of the area you want: nearest and farthest from the base,
furthest right and left, lowest and highest. Press Enter at each point; type d when done."""


def _teach(ask, say, joint_reader, port: str, calibration_file: Path):
    """(tip points, proposed sector) from points the user shows by hand, or None."""
    say(TEACH_INSTRUCTIONS)
    joints: list[dict[str, float]] = []
    try:
        with joint_reader(port, calibration_file) as read:
            while True:
                answer = ask(f"Point {len(joints) + 1}: move the tip there and press Enter "
                             "(d = done)", "").strip().lower()
                if answer != "d":
                    joints.append(read())
                elif len(joints) < 2:
                    say("Show at least two points, then type d.")
                else:
                    break
    except _Back:
        raise
    except Exception as exc:  # noqa: BLE001 reported, the user can still type the numbers
        say(f"Could not read the arm: {exc}")
        return None
    points = [_kinematics().fk(j).xyz for j in joints]
    ws = _sector_from_points(points)
    flat = [f for f in WS_FIELDS if ws[f][0] >= ws[f][1]]
    if flat:
        say(f"The points do not spread out in {' or '.join(flat)}: show points further apart.")
        return None
    return points, ws


# --- workspace picture ---------------------------------------------------------------

BG = (246, 241, 230)       # cream
INK = (34, 34, 38)
MUTED = (150, 144, 132)
BASE_FILL = (222, 214, 198)
ACCENT = (18, 104, 112)    # deep teal, the one accent: the workspace
DIAGRAM_SIZE = (1560, 900)  # width, height
_PANEL = 700  # px, the top view is _PANEL square


def _put(img, text, org, scale=0.6, color=INK, thick=1, serif=False, anchor="left"):
    import cv2

    font = cv2.FONT_HERSHEY_TRIPLEX if serif else cv2.FONT_HERSHEY_SIMPLEX
    (w, _), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = int(org[0]), int(org[1])
    x -= {"left": 0, "center": w // 2, "right": w}[anchor]
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def _dashed(img, pts, color, thick=1, dash=9):
    import cv2

    on, run = True, 0.0
    for a, b in itertools.pairwise(pts):
        seg = math.dist(a, b)
        if on:
            cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), color, thick, cv2.LINE_AA)
        run += seg
        if run >= dash:
            on, run = not on, 0.0


def _shade(img, poly, color, alpha=0.22):
    import cv2
    import numpy as np

    over = img.copy()
    cv2.fillPoly(over, [np.int32(poly)], color, cv2.LINE_AA)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)


def _ruler(img, x, y, s_px):
    import cv2

    ten = round(0.10 * s_px)
    cv2.line(img, (x, y), (x + ten, y), INK, 2, cv2.LINE_AA)
    for i in range(3):
        tx = x + i * ten // 2
        cv2.line(img, (tx, y - (8 if i != 1 else 5)), (tx, y), INK, 2, cv2.LINE_AA)
    _put(img, "10 cm", (x + ten + 10, y + 5), 0.5)


def _arrow(img, a, b, label, label_at):
    import cv2

    cv2.arrowedLine(img, tuple(map(int, a)), tuple(map(int, b)), INK, 2, cv2.LINE_AA, tipLength=0.18)
    _put(img, label, label_at, 0.55)


def workspace_diagram(ws: dict, points: list | None = None):
    """RGB picture of the SO-101 from above and from the side with the workspace `ws`
    ({radius m, angle deg, z m}) shaded, numbers in cm and degrees, and taught tip points."""
    import cv2
    import numpy as np

    width, height = DIAGRAM_SIZE
    img = np.full((height, width, 3), BG, np.uint8)
    geo = _arm_geometry()
    ax = so101.PAN_AXIS_X_M
    (r0, r1), (a0, a1), (z0, z1) = (ws[f] for f in WS_FIELDS)
    top_reach = (geo["lift_x"] - ax) + geo["reach"]  # around the turning axis, at shoulder height
    half = max(top_reach, r1) + 0.04
    s_px = _PANEL / (2 * half)
    left1, left2, top = 40, 40 + _PANEL + 80, 150

    _put(img, "Workspace", (40, 62), 1.5, serif=True, thick=2)
    _put(img, f"The gripper tip stays {_ws_text(ws)}.", (40, 104), 0.68)

    # from above: x to the right, y (the robot's left) up
    def p1(x, y):
        return (left1 + (x - (ax - half)) * s_px, top + (half - y) * s_px)

    _put(img, "FROM ABOVE", (left1, top - 14), 0.55, MUTED, 1)
    cv2.rectangle(img, (left1, top), (left1 + _PANEL, top + _PANEL), BASE_FILL, 1)
    circle = [p1(ax + top_reach * math.cos(t), top_reach * math.sin(t))
              for t in np.linspace(0, 2 * math.pi, 241)]
    _dashed(img, circle, MUTED)
    _put(img, "full reach", p1(ax, top_reach + 0.012), 0.5, MUTED, anchor="center")
    arc = np.radians(np.linspace(a0, a1, max(2, int(a1 - a0) + 1)))
    sector = ([p1(ax + r1 * math.cos(t), r1 * math.sin(t)) for t in arc]
              + [p1(ax + r0 * math.cos(t), r0 * math.sin(t)) for t in arc[::-1]])
    _shade(img, sector, ACCENT)
    cv2.polylines(img, [np.int32(sector)], True, ACCENT, 3, cv2.LINE_AA)
    _dashed(img, [p1(ax, 0), p1(ax + half - 0.01, 0)], MUTED)
    _put(img, "0 deg, straight ahead", p1(ax + half - 0.015, 0.012), 0.48, MUTED, anchor="right")
    for a in (a0, a1):
        t = math.radians(a)
        side = "left" if a > 0 else "right" if a < 0 else "ahead"
        at = p1(ax + (r1 + 0.03) * math.cos(t), (r1 + 0.03) * math.sin(t))
        _put(img, f"{_num(a)} deg {side}", (at[0], at[1] + 6), 0.58, ACCENT, 2, anchor="center")
    mid = math.radians((a0 + a1) / 2)
    for r in (r0, r1):
        at = p1(ax + r * math.cos(mid), r * math.sin(mid))
        cv2.circle(img, tuple(map(int, at)), 4, ACCENT, -1, cv2.LINE_AA)
        _put(img, f"{_typed('radius', r)} cm", (at[0] + 8, at[1] + 24), 0.58, ACCENT, 2)
    foot = [p1(x, y) for x, y in so101.BASE_FOOTPRINT_M]
    cv2.fillPoly(img, [np.int32(foot)], BASE_FILL, cv2.LINE_AA)
    cv2.polylines(img, [np.int32(foot)], True, INK, 2, cv2.LINE_AA)
    origin = p1(0, 0)
    _arrow(img, origin, p1(0.0, 0.10), "y left", (origin[0] - 70, p1(0, 0.10)[1] - 6))
    _arrow(img, p1(-0.10, -0.09), p1(0.0, -0.09), "x forward",
           (p1(-0.10, 0)[0], p1(0, -0.115)[1]))
    cv2.circle(img, tuple(map(int, origin)), 5, INK, -1, cv2.LINE_AA)
    _put(img, "origin", (origin[0] - 14, origin[1] + 5), 0.5, anchor="right")
    axis_px = tuple(map(int, p1(ax, 0)))
    cv2.circle(img, axis_px, 7, INK, 2, cv2.LINE_AA)
    cv2.circle(img, axis_px, 2, INK, -1, cv2.LINE_AA)
    label = p1(ax + 0.02, 0.085)
    cv2.line(img, axis_px, (int(label[0]) - 4, int(label[1]) + 4), INK, 1, cv2.LINE_AA)
    _put(img, "turning axis", label, 0.5)

    # from the side: x to the right, z up; the band turns with the base
    z_top = geo["lift_z"] + geo["reach"] + 0.03
    z_top = max(z_top, z1 + 0.05)

    def p2(x, z):
        return (left2 + (x - (ax - half)) * s_px, top + (z_top - z) * s_px)

    _put(img, "FROM THE SIDE (the band turns with the base)", (left2, top - 14), 0.55, MUTED, 1)
    table = p2(ax - half, 0)[1]
    cv2.line(img, (left2, int(table)), (left2 + _PANEL, int(table)), INK, 2, cv2.LINE_AA)
    for hx in range(left2, left2 + _PANEL, 18):
        cv2.line(img, (hx, int(table) + 14), (hx + 12, int(table) + 2), MUTED, 1, cv2.LINE_AA)
    _put(img, "table", (left2 + _PANEL - 4, table + 32), 0.5, MUTED, anchor="right")
    lift = (geo["lift_x"], geo["lift_z"])
    reach_arc = [p2(lift[0] + geo["reach"] * math.cos(t), lift[1] + geo["reach"] * math.sin(t))
                 for t in np.linspace(-math.pi, math.pi, 241)
                 if lift[1] + geo["reach"] * math.sin(t) >= 0]
    _dashed(img, reach_arc, MUTED)
    _put(img, "full reach", p2(lift[0], lift[1] + geo["reach"] + 0.012), 0.5, MUTED,
         anchor="center")
    band = [p2(ax + r0, z0), p2(ax + r1, z0), p2(ax + r1, z1), p2(ax + r0, z1)]
    _shade(img, band, ACCENT)
    cv2.polylines(img, [np.int32(band)], True, ACCENT, 3, cv2.LINE_AA)
    for z in (z0, z1):
        at = p2(ax + r1, z)
        _put(img, f"{_typed('z', z)} cm", (at[0] + 10, at[1] + (6 if z == z1 else -6)), 0.58,
             ACCENT, 2)
    for r in (r0, r1):
        at = p2(ax + r, z1)
        _put(img, f"{_typed('radius', r)} cm", (at[0], at[1] - 12), 0.58, ACCENT, 2,
             anchor="center")
    base = [p2(-0.0224, 0), p2(0.0646, 0), p2(0.0646, so101.BASE_HEIGHT_M),
            p2(-0.0224, so101.BASE_HEIGHT_M)]
    cv2.fillPoly(img, [np.int32(base)], BASE_FILL, cv2.LINE_AA)
    cv2.polylines(img, [np.int32(base)], True, INK, 2, cv2.LINE_AA)
    _dashed(img, [p2(ax, 0), p2(ax, z_top - 0.02)], INK)
    _put(img, "turning axis", p2(ax - 0.008, 0.25), 0.5, anchor="right")
    cv2.circle(img, tuple(map(int, p2(*lift))), 5, INK, 2, cv2.LINE_AA)
    _put(img, "shoulder", (p2(*lift)[0] - 12, p2(*lift)[1] - 10), 0.45, MUTED, anchor="right")
    o2 = p2(0, 0)
    _arrow(img, (o2[0], o2[1] + 40), (p2(0.10, 0)[0], o2[1] + 40), "x forward",
           (p2(0.10, 0)[0] + 8, o2[1] + 46))
    _arrow(img, p2(-0.07, 0), p2(-0.07, 0.10), "z up", (p2(-0.07, 0)[0] - 50, p2(0, 0.11)[1]))
    cv2.circle(img, tuple(map(int, o2)), 5, INK, -1, cv2.LINE_AA)
    _put(img, "origin", (o2[0] - 10, o2[1] + 24), 0.5, anchor="right")

    for n, p in enumerate(points or [], 1):
        r, a, z = _polar(p)
        for at in (p1(p[0], p[1]), p2(ax + r, z)):
            c = tuple(map(int, at))
            cv2.circle(img, c, 7, ACCENT, -1, cv2.LINE_AA)
            cv2.circle(img, c, 7, INK, 1, cv2.LINE_AA)
            _put(img, str(n), (c[0] + 10, c[1] + 5), 0.5, INK, 1)

    _ruler(img, left1 + 16, top + _PANEL - 18, s_px)
    _ruler(img, left2 + 16, top + _PANEL - 18, s_px)
    _put(img, "Measured from the turning axis, about 6 cm in front of the back edge of the base. "
         "Angles: 0 = straight ahead, positive = the robot's left.", (40, height - 26), 0.55,
         MUTED)
    return img


class _Back(Exception):
    """The user typed b: return to the previous step."""


Answers = dict[str, tuple[str | None, str]]  # prompt: (default it was asked with, answer)


def _step_ask(ask: Ask, earlier: Answers, now: Answers) -> Ask:
    """ask() for one step: b goes back, and the step's earlier answers become the defaults
    (unless the question now comes with a different default, e.g. a taught workspace)."""

    def step_ask(prompt: str, default: str | None = None) -> str:
        was_default, was = earlier.get(prompt, (default, default))
        answer = ask(prompt, was if was_default == default else default)
        if answer.strip().lower() == "b":
            raise _Back
        now[prompt] = (default, answer)
        return answer

    return step_ask


def _summary(s: dict) -> str:
    cams = ", ".join(f"{n} {c.device} (rotation {c.rotation})" for n, c in s["cams"].items()) or "none"
    ws = _ws_text(s["workspace"])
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
    joint_reader: Callable = lerobot_joint_reader,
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
        s["robot_id"], s["copy_from"], s["calibration_file"] = robot_id, None, None
        note = f"none yet (calibrate later as {target})"
        if (src is not None or choice.lower() == "c") and target.exists() and ask(
            f"Replace the existing calibration {target}? (y/n)", "n"
        ).lower() != "y":
            note = f"keep the existing {target}"
            s["calibration_file"] = target
        elif src is not None:
            s["copy_from"] = s["calibration_file"] = src
            note = f"copy {src} to {target}"
        elif choice.lower() == "c":
            say(CALIBRATION_INSTRUCTIONS)
            say("This runs now, before the summary: going back later does not undo it.")
            ask("Press Enter when you are holding the arm and ready", "")
            calibrate(s["port"], robot_id, calibration_dir)
            note = f"calibrated by hand, saved as {target}"
            s["calibration_file"] = target
        elif target.exists():
            note = f"existing {target}"
            s["calibration_file"] = target
        s["calibration_note"] = note

    def workspace_step(ask):
        ws = dict(s.get("workspace", so101.DEFAULT_WORKSPACE))
        picture = cache_dir / "setup-workspace.png"
        say(so101.WORKSPACE_INTRO)
        say(f"Opening {picture}: the robot from above and from the side, the workspace shaded. "
            "It is redrawn after each answer.")
        _show(picture, workspace_diagram(ws), say, open_file)
        calibration_file = s.get("calibration_file")
        while calibration_file is not None:
            if ask("Workspace: Enter = type the numbers, t = teach it by moving the arm by hand",
                   "").strip().lower() != "t":
                break
            taught = _teach(ask, say, joint_reader, s["port"], calibration_file)
            if taught is None:
                continue
            points, ws = taught
            _show(picture, workspace_diagram(ws, points), say, open_file)
            say(f"From your points: {_ws_text(ws)}.")
            if ask("Use this workspace? (y = keep it, n = edit the numbers)",
                   "y").strip().lower().startswith("y"):
                s["workspace"] = ws
                return
            break
        for field in WS_FIELDS:
            ws[field] = _ask_range(ask, say, field, ws[field])
            _show(picture, workspace_diagram(ws), say, open_file)
        s["workspace"] = ws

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
    answers: list[Answers] = [{} for _ in steps]
    i = 0
    while i < len(steps):
        now: Answers = {}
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
