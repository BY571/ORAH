import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from orah import setup_wizard, so101
from orah.backends.fake import FakeCamera
from orah.config import load_config


def scripted(answers: dict[str, str], log: list[str] | None = None):
    """ask() that answers by prompt substring and fails loudly on an unexpected prompt."""

    def ask(prompt, default=None):
        if log is not None:
            log.append(prompt)
        for key, value in answers.items():
            if key in prompt:
                return value
        if default is not None:
            return default
        raise AssertionError(f"unscripted prompt: {prompt}")

    return ask


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))
    opened: list[Path] = []
    return {
        "config_path": tmp_path / "config.yaml",
        "serial_ports": lambda: [("/dev/ttyACM0", "SO101"), ("/dev/ttyACM1", "other")],
        "cameras": lambda: [("/dev/v4l/by-id/cam-a", "Wrist Cam (USB port 1-1)"),
                            ("/dev/v4l/by-id/cam-b", "Table Cam (USB port 1-2)")],
        "calibrations": list,
        "camera_factory": lambda n, c: FakeCamera(n),
        "open_file": opened.append,
        "cache_dir": tmp_path / "cache",
        "say": lambda s: None,
        "daemon_running": lambda: False,
        "opened": opened,
    }


def _camera_shots(env):
    return [p.name for p in env["opened"] if p.name != "setup-workspace.png"]


def _run(env, answers, **over):
    kw = {k: v for k, v in env.items() if k != "opened"}
    kw["ask"] = scripted(answers)
    kw.update(over)
    return setup_wizard.run(**kw)


def test_wizard_writes_loadable_config(env):
    path = _run(env, {"arm's USB port": "2", "wrist camera": "1", "overview camera": "2"})
    cfg = load_config(path)
    assert cfg.robot.port == "/dev/ttyACM1"
    assert cfg.robot.backend == "lerobot"
    assert cfg.cameras["wrist"].device == "/dev/v4l/by-id/cam-a"
    assert cfg.cameras["overview"].device == "/dev/v4l/by-id/cam-b"
    ws = cfg.robot.workspace
    assert (ws.radius, ws.angle, ws.z) == ((0.12, 0.35), (-60.0, 60.0), (0.0, 0.30))
    assert cfg.default_agent == "claude"
    # the numbered contact sheet first, then a frame per chosen camera for its rotation
    assert _camera_shots(env) == ["setup-cameras.png", "setup-wrist.png", "setup-overview.png"]
    assert all(p.is_file() and p.stat().st_size > 0 for p in env["opened"])


def test_wizard_rotation_is_reshown_and_saved(env):
    log: list[str] = []
    answers = iter(["n", "90", "y"])  # not like that -> rotate 90 -> accept
    base = scripted({"arm's USB port": "1", "wrist camera": "1", "overview camera": ""}, log)

    def ask(prompt, default=None):
        if "look like that" in prompt or "Rotation" in prompt:
            return next(answers)
        return base(prompt, default)

    path = _run(env, {}, ask=ask)
    assert load_config(path).cameras["wrist"].rotation == 90
    assert _camera_shots(env) == ["setup-cameras.png", "setup-wrist.png", "setup-wrist.png"]


def test_wizard_imports_calibration_file(env, tmp_path):
    src = tmp_path / "mine.json"
    src.write_text(json.dumps({"shoulder_pan": {}}))
    path = _run(env, {"Calibration:": str(src), "Robot id": "bob",
                      "arm's USB port": "1", "wrist camera": "", "overview camera": ""})
    cfg = load_config(path)
    target = cfg.robot.calibration_dir / "bob.json"
    assert cfg.robot.robot_id == "bob"
    assert target.read_text() == src.read_text()


def test_wizard_calibrate_prints_instructions_before_calling_lerobot(env):
    events: list[str] = []
    _run(
        env,
        {"Calibration:": "c", "arm's USB port": "1", "wrist camera": "", "overview camera": ""},
        say=lambda s: events.append("say:" + s.splitlines()[0]),
        calibrate=lambda port, rid, cdir: events.append(f"calibrate:{port}:{rid}"),
    )
    assert events.index("say:" + setup_wizard.CALIBRATION_INSTRUCTIONS.splitlines()[0]) < events.index(
        "calibrate:/dev/ttyACM0:my_so101"
    )


def test_wizard_broken_camera_is_skipped_not_fatal(env):
    class Dead(FakeCamera):
        def open(self):
            raise OSError("busy")

    path = _run(env, {"arm's USB port": "1", "wrist camera": "1", "overview camera": "2"},
                camera_factory=lambda n, c: Dead(n) if c.device.endswith("cam-a") else FakeCamera(n))
    assert list(load_config(path).cameras) == ["overview"]


def _boom(*a, **k):
    raise AssertionError("touched hardware or files before overwrite consent")


def test_wizard_asks_overwrite_first_and_touches_nothing_when_declined(env, tmp_path):
    env["config_path"].write_text("keep me")
    calib = tmp_path / "data" / "calibration" / "my_so101.json"
    calib.parent.mkdir(parents=True)
    calib.write_text("old calibration")
    env.update(serial_ports=_boom, cameras=_boom, camera_factory=_boom, calibrations=_boom)
    with pytest.raises(SystemExit):
        _run(env, {"Overwrite": "n", "Calibration:": "c"}, calibrate=_boom)
    assert env["config_path"].read_text() == "keep me"
    assert calib.read_text() == "old calibration"


def test_wizard_existing_calibration_kept_unless_confirmed(env, tmp_path):
    src = tmp_path / "new.json"
    src.write_text("new")
    answers = {"Calibration:": str(src), "Robot id": "my_so101",
               "arm's USB port": "1", "wrist camera": "", "overview camera": ""}
    calib = tmp_path / "data" / "calibration" / "my_so101.json"
    calib.parent.mkdir(parents=True)
    calib.write_text("old")
    _run(env, answers)  # default is no
    assert calib.read_text() == "old"
    env["config_path"].unlink()
    _run(env, {**answers, "Replace the existing calibration": "y"})
    assert calib.read_text() == "new"


def test_wizard_existing_calibration_not_recalibrated_without_consent(env, tmp_path):
    calib = tmp_path / "data" / "calibration" / "my_so101.json"
    calib.parent.mkdir(parents=True)
    calib.write_text("old")
    _run(env, {"Calibration:": "c", "arm's USB port": "1", "wrist camera": "", "overview camera": ""},
         calibrate=_boom)


def test_wizard_config_is_validated_on_a_temp_file_and_swapped_atomically(env, monkeypatch):
    env["config_path"].write_text("keep me")
    seen = []
    real = setup_wizard.load_config

    def spy(path):
        seen.append(Path(path))
        return real(path)

    monkeypatch.setattr(setup_wizard, "load_config", spy)
    path = _run(env, {"Overwrite": "y", "arm's USB port": "1", "wrist camera": "", "overview camera": ""})
    assert seen and seen[0] != path and seen[0].parent == path.parent
    assert not seen[0].exists() and real(path).robot.port == "/dev/ttyACM0"


def test_wizard_config_failing_load_leaves_old_file_byte_identical(env, monkeypatch):
    from orah.config import ConfigError

    env["config_path"].write_bytes(b"old\xff bytes")

    def fail(path):
        raise ConfigError("nope")

    monkeypatch.setattr(setup_wizard, "load_config", fail)
    with pytest.raises(SystemExit):
        _run(env, {"Overwrite": "y", "arm's USB port": "1", "wrist camera": "", "overview camera": ""})
    assert env["config_path"].read_bytes() == b"old\xff bytes"
    assert sorted(p.name for p in env["config_path"].parent.iterdir()) == ["cache", "config.yaml"]


def test_wizard_stops_when_orahd_is_running_before_touching_the_port(env):
    env.update(serial_ports=_boom, daemon_running=lambda: True)
    with pytest.raises(SystemExit) as exc:
        _run(env, {})
    assert "orahd" in str(exc.value)


def test_wizard_bad_rotation_reasks(env):
    answers = iter(["n", "45", "90", "y"])
    base = scripted({"arm's USB port": "1", "wrist camera": "1", "overview camera": ""})

    def ask(prompt, default=None):
        if "look like that" in prompt or "Rotation" in prompt:
            return next(answers)
        return base(prompt, default)

    path = _run(env, {}, ask=ask)
    assert load_config(path).cameras["wrist"].rotation == 90


# --- camera discovery -------------------------------------------------------------------

def _fake_v4l(tmp_path):
    """by-id links to /dev/videoN plus the sysfs name and USB device link for each node."""
    dev, by_id, sysfs = tmp_path / "dev", tmp_path / "by-id", tmp_path / "sys"
    dev.mkdir(), by_id.mkdir()
    nodes = {0: ("Arducam USB Camera", "1-2:1.0"), 1: ("Arducam USB Camera", "1-2:1.0"),
             2: ("HD Webcam C270", "3-1.4:1.0")}
    for n, (name, usb) in nodes.items():
        (dev / f"video{n}").touch()
        d = sysfs / f"video{n}"
        d.mkdir(parents=True)
        (d / "name").write_text(name + "\n")
        usbdir = tmp_path / "devices" / "usb1" / usb
        usbdir.mkdir(parents=True, exist_ok=True)
        (d / "device").symlink_to(usbdir)
    (by_id / "usb-Arducam_USB_Camera_SN1-video-index0").symlink_to(dev / "video0")
    (by_id / "usb-Arducam_USB_Camera_SN1-video-index1").symlink_to(dev / "video1")  # metadata
    (by_id / "usb-046d_C270_ABC-video-index0").symlink_to(dev / "video2")
    return by_id, sysfs


def test_list_cameras_keeps_capture_nodes_with_readable_labels(tmp_path):
    by_id, sysfs = _fake_v4l(tmp_path)
    assert setup_wizard.list_cameras(by_id, sysfs) == [
        (str(by_id / "usb-046d_C270_ABC-video-index0"), "HD Webcam C270 (USB port 3-1.4)"),
        (str(by_id / "usb-Arducam_USB_Camera_SN1-video-index0"), "Arducam USB Camera (USB port 1-2)"),
    ]


def test_list_cameras_without_sysfs_falls_back_to_the_link_name(tmp_path):
    by_id, _ = _fake_v4l(tmp_path)
    cams = setup_wizard.list_cameras(by_id, tmp_path / "nowhere")
    assert [label for _, label in cams] == ["usb-046d_C270_ABC-video-index0",
                                             "usb-Arducam_USB_Camera_SN1-video-index0"]


# --- contact sheet ----------------------------------------------------------------------

def test_contact_sheet_numbers_every_tile_and_greys_failures():
    import numpy as np

    black = np.zeros((480, 640, 3), np.uint8)
    sheet = setup_wizard.contact_sheet([("Cam A", black, None), ("Cam B", None, "busy")])
    assert sheet.shape == (480, 1280, 3)
    left, right = sheet[:, :640], sheet[:, 640:]
    assert left[:150, :150].max() > 200  # big white number burned into the black frame
    assert left[-40:].max() > 200  # label at the bottom
    assert abs(int(np.median(right)) - 128) < 10  # failed camera: grey tile
    assert right[150:330].max() > 200  # with its "no image" text


def test_contact_sheet_wraps_to_rows_of_three():
    import numpy as np

    frames = [(f"c{i}", np.zeros((240, 320, 3), np.uint8), None) for i in range(4)]
    assert setup_wizard.contact_sheet(frames).shape == (960, 1920, 3)


def test_wizard_retake_regrabs_the_sheet(env):
    grabs: list[str] = []

    def factory(n, c):
        grabs.append(c.device)
        return FakeCamera(n)

    picks = iter(["r", "1"])
    base = scripted({"arm's USB port": "1", "overview camera": ""})

    def ask(prompt, default=None):
        return next(picks) if "wrist camera" in prompt else base(prompt, default)

    path = _run(env, {}, ask=ask, camera_factory=factory)
    assert grabs[:4] == ["/dev/v4l/by-id/cam-a", "/dev/v4l/by-id/cam-b"] * 2
    assert [p.name for p in env["opened"]][:2] == ["setup-cameras.png", "setup-cameras.png"]
    assert load_config(path).cameras["wrist"].device == "/dev/v4l/by-id/cam-a"


def test_wizard_rotation_frame_is_labelled(env):
    import cv2
    import numpy as np

    _run(env, {"arm's USB port": "1", "wrist camera": "1", "overview camera": ""})
    shown = cv2.imread(str(env["cache_dir"] / "setup-wrist.png"))
    raw = cv2.cvtColor(_raw_frame(), cv2.COLOR_RGB2BGR)
    assert shown.shape == raw.shape and not np.array_equal(shown, raw)


def _raw_frame():
    cam = FakeCamera("wrist")
    cam.open()
    return cam.grab()


# --- arm port ---------------------------------------------------------------------------

def _port_sequence(*lists):
    calls = list(lists)

    def ports():
        return calls.pop(0) if len(calls) > 1 else calls[0]

    return ports


def test_wizard_detects_the_arm_port_by_unplugging(env):
    log: list[str] = []
    env["serial_ports"] = _port_sequence(
        [("/dev/ttyACM0", "a"), ("/dev/ttyACM1", "b")],  # start
        [("/dev/ttyACM1", "b")],  # unplugged
        [("/dev/ttyACM1", "b"), ("/dev/ttyACM2", "a")],  # plugged back, new name
    )
    picks = iter(["d", "1"])  # a failed detect falls back to "1", the wrong port
    base = scripted({"wrist camera": "", "overview camera": ""}, log)

    def ask(prompt, default=None):
        return next(picks) if "arm's USB port" in prompt else base(prompt, default)

    path = _run(env, {}, ask=ask)
    assert load_config(path).robot.port == "/dev/ttyACM2"
    assert any("Unplug" in p for p in log) and any("Plug it back" in p for p in log)


def test_wizard_port_detect_without_change_asks_again(env):
    said: list[str] = []
    ports = [("/dev/ttyACM0", "a"), ("/dev/ttyACM1", "b")]
    env["serial_ports"] = lambda: ports
    picks = iter(["d", "2"])
    base = scripted({"wrist camera": "", "overview camera": ""})

    def ask(prompt, default=None):
        return next(picks) if "arm's USB port" in prompt else base(prompt, default)

    path = _run(env, {}, ask=ask, say=said.append)
    assert load_config(path).robot.port == "/dev/ttyACM1"
    assert any("no new port" in s for s in said)


# --- calibration ------------------------------------------------------------------------

def test_wizard_lists_found_lerobot_calibrations_and_imports_by_number(env, tmp_path):
    found = tmp_path / "lerobot" / "arm_left.json"
    found.parent.mkdir()
    found.write_text('{"shoulder_pan": {}}')
    log: list[str] = []
    said: list[str] = []
    path = _run(env, {}, calibrations=lambda: [found], say=said.append,
                ask=scripted({"arm's USB port": "1", "wrist camera": "", "overview camera": "",
                              "Calibration:": "1"}, log))
    cfg = load_config(path)
    assert cfg.robot.robot_id == "arm_left"
    assert (cfg.robot.calibration_dir / "arm_left.json").read_text() == found.read_text()
    assert not any("Robot id" in p for p in log)  # the file name is the robot id
    assert any("arm_left" in s and "20" in s for s in said)  # listed by name with its date


def test_lerobot_calibration_files_respect_hf_env(tmp_path, monkeypatch):
    import sys

    d = tmp_path / "calib" / "robots" / "so_follower"
    d.mkdir(parents=True)
    (d / "a.json").write_text("{}")
    (d / "notes.txt").write_text("")
    monkeypatch.setitem(sys.modules, "lerobot.utils.constants", None)  # lerobot missing
    monkeypatch.setenv("HF_LEROBOT_CALIBRATION", str(tmp_path / "calib"))
    assert setup_wizard.lerobot_calibration_files() == [d / "a.json"]
    monkeypatch.delenv("HF_LEROBOT_CALIBRATION")
    monkeypatch.setenv("HF_LEROBOT_HOME", str(tmp_path / "home"))
    assert setup_wizard.lerobot_calibration_root() == tmp_path / "home" / "calibration"
    monkeypatch.delenv("HF_LEROBOT_HOME")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert setup_wizard.lerobot_calibration_root() == tmp_path / "hf" / "lerobot" / "calibration"


def test_wizard_port_detect_refuses_to_guess_between_two_new_ports(env):
    said: list[str] = []
    env["serial_ports"] = _port_sequence([("/dev/ttyACM0", "a")], [],
                                         [("/dev/ttyACM1", "a"), ("/dev/ttyUSB0", "b")])
    picks = iter(["d", "2"])
    base = scripted({"wrist camera": "", "overview camera": ""})

    def ask(prompt, default=None):
        return next(picks) if "arm's USB port" in prompt else base(prompt, default)

    path = _run(env, {}, ask=ask, say=said.append)
    assert load_config(path).robot.port == "/dev/ttyUSB0"
    assert any("several new ports" in s for s in said)


# --- rotation wording -------------------------------------------------------------------

def test_wizard_rotation_rules_name_what_to_look_for(env):
    said: list[str] = []
    log: list[str] = []
    _run(env, {}, say=said.append,
         ask=scripted({"arm's USB port": "1", "wrist camera": "1", "overview camera": "2"}, log))
    assert any("gripper jaws are at the bottom" in s for s in said)
    assert any("robot and the whole table area it works on are well visible" in s for s in said)
    assert sum("Does it look like that? (y/n)" in p for p in log) == 2
    assert not any("upright" in p for p in log)


def test_wizard_rotation_preview_carries_a_hint_at_the_top(env):
    import cv2
    import numpy as np

    _run(env, {"arm's USB port": "1", "wrist camera": "1", "overview camera": ""})
    shown = cv2.imread(str(env["cache_dir"] / "setup-wrist.png"))
    raw = cv2.cvtColor(_raw_frame(), cv2.COLOR_RGB2BGR)
    assert not np.array_equal(shown[:60], raw[:60])  # hint text, apart from the bottom label band


# --- going back -------------------------------------------------------------------------

def queued(answers: dict[str, list[str]], log: list[tuple[str, str | None]]):
    """ask() that pops answers per prompt substring (blank = Enter, takes the default like
    default_ask), then falls back to the default."""

    def ask(prompt, default=None):
        log.append((prompt, default))
        for key, values in answers.items():
            if key in prompt and values:
                return values.pop(0) or (default or "")
        if default is not None:
            return default
        raise AssertionError(f"unscripted prompt: {prompt}")

    return ask


def _defaults(log, key):
    return [d for p, d in log if key in p]


def test_back_from_cameras_returns_to_port_with_the_earlier_answer_as_default(env):
    log: list = []
    path = _run(env, {}, ask=queued({"arm's USB port": ["2", ""], "wrist camera": ["b", ""],
                                     "overview camera": [""]}, log))
    assert load_config(path).robot.port == "/dev/ttyACM1"  # blank took the remembered "2"
    assert _defaults(log, "arm's USB port") == ["1", "2"]


def test_back_from_summary_returns_to_model_and_keeps_answers(env):
    log: list = []
    said: list[str] = []
    path = _run(env, {}, say=said.append,
                ask=queued({"arm's USB port": ["1"], "wrist camera": [""], "overview camera": [""],
                            "Anthropic model": ["claude-x", ""], "Write this config": ["b", "y"]}, log))
    assert load_config(path).agents["claude"].model == "claude-x"
    assert _defaults(log, "Anthropic model") == ["claude-sonnet-4-5", "claude-x"]
    prompts = [p for p, _ in log]
    first_write = next(i for i, p in enumerate(prompts) if "Write this config" in p)
    assert "Anthropic model" in prompts[first_write + 1]
    assert sum("arm's USB port" in p for p in prompts) == 1  # earlier steps not re-asked
    assert any("claude-x" in s and "/dev/ttyACM0" in s for s in said)  # the summary


def test_b_at_the_first_step_says_there_is_nothing_before_it(env):
    said: list[str] = []
    log: list = []
    path = _run(env, {}, say=said.append,
                ask=queued({"arm's USB port": ["b", "2"], "wrist camera": [""], "overview camera": [""]},
                           log))
    assert load_config(path).robot.port == "/dev/ttyACM1"
    assert any("nothing before" in s.lower() for s in said)


def test_nothing_is_written_or_copied_before_the_final_yes(env, tmp_path):
    src = tmp_path / "mine.json"
    src.write_text('{"shoulder_pan": {}}')
    target = tmp_path / "data" / "calibration" / "bob.json"
    seen: list[bool] = []

    def ask(prompt, default=None):
        if "Write this config" in prompt:
            seen.append(env["config_path"].exists() or target.exists())
            return "b" if len(seen) == 1 else "n"
        return scripted({"Calibration:": str(src), "Robot id": "bob", "arm's USB port": "1",
                         "wrist camera": "", "overview camera": ""})(prompt, default)

    with pytest.raises(SystemExit):
        _run(env, {}, ask=ask)
    assert seen == [False, False]
    assert not env["config_path"].exists() and not target.exists()


# --- local model endpoint -------------------------------------------------------------

BASE = {"arm's USB port": "1", "wrist camera": "", "overview camera": ""}


def _local_env(env, ids=("other", "Qwen3.8-Flash-Next"), fail=False):
    asked: list[str] = []
    checked: list = []

    def list_models(url):
        asked.append(url)
        if fail:
            raise ConnectionError("refused")
        return list(ids)

    def check_model(name, cfg):
        checked.append((name, cfg))
        return True

    return {"list_models": list_models, "check_model": check_model}, asked, checked


def test_local_endpoint_is_picked_by_number_and_becomes_the_default_agent(env):
    seams, asked, checked = _local_env(env)
    path = _run(env, {**BASE, "(a) Anthropic API or (l) local": "l", "Base URL": "http://spark:8888/v1",
                      "Number of the model": "2", "model check": "y"}, **seams)
    cfg = load_config(path)
    assert cfg.default_agent == "local" and list(cfg.agents) == ["local"]
    a = cfg.agents["local"]
    assert (a.kind, a.provider, a.endpoint, a.model) == (
        "local", "openai_compat", "http://spark:8888/v1", "Qwen3.8-Flash-Next")
    assert asked == ["http://spark:8888/v1"]
    assert [(n, c.model) for n, c in checked] == [("local", "Qwen3.8-Flash-Next")]


def test_local_endpoint_default_url_and_declined_check(env):
    seams, asked, checked = _local_env(env)
    log: list = []
    path = _run(env, {}, ask=queued({**{k: [v] for k, v in BASE.items()},
                                     "(a) Anthropic API or (l) local": ["l"], "Base URL": [""],
                                     "Number of the model": ["9", "1"], "model check": ["n"]}, log),
                **seams)
    assert asked == ["http://localhost:8000/v1"]
    assert load_config(path).agents["local"].model == "other"
    assert sum("Number of the model" in p for p, _ in log) == 2  # 9 is out of range: asked again
    assert checked == []


def test_local_endpoint_without_a_model_list_asks_for_the_id(env):
    seams, _, _ = _local_env(env, fail=True)
    said: list[str] = []
    path = _run(env, {**BASE, "(a) Anthropic API or (l) local": "l", "Model id": "my-model",
                      "model check": "n"}, say=said.append, **seams)
    assert load_config(path).agents["local"].model == "my-model"
    assert any("refused" in s for s in said)


def test_back_from_the_local_model_returns_to_the_choice(env):
    seams, _, checked = _local_env(env)
    log: list = []
    path = _run(env, {}, ask=queued({**{k: [v] for k, v in BASE.items()},
                                     "(a) Anthropic API or (l) local": ["l", "a"], "Base URL": ["b"]},
                                    log), **seams)
    cfg = load_config(path)
    assert cfg.default_agent == "claude" and cfg.agents["claude"].kind == "api"
    assert _defaults(log, "(a) Anthropic API or (l) local") == ["a", "l"]
    assert checked == []


# --- workspace sector -----------------------------------------------------------------

Q_RADIUS, Q_ANGLE, Q_Z = (so101.WORKSPACE_QUESTIONS[k][0] for k in ("radius", "angle", "z"))
TEACH = "t = teach it"
NEAR = {"shoulder_pan": 0.0, "shoulder_lift": -90.0, "elbow_flex": 90.0, "wrist_flex": 0.0,
        "wrist_roll": 0.0, "gripper": 0.0}                       # r 21.2 cm, 0 deg, z 14.2 cm
FAR_RIGHT = {**NEAR, "shoulder_pan": 30.0, "shoulder_lift": 0.0, "elbow_flex": 0.0}  # 35.3, -30, 22.7
LOW_LEFT = {**NEAR, "shoulder_pan": -40.0, "shoulder_lift": 0.0}                     # 5.6, 40, -6.5


def _reader(poses, log):
    @contextlib.contextmanager
    def joint_reader(port, calibration_file):
        log.append(("open", port, calibration_file))
        it = iter(poses)
        try:
            yield lambda: dict(next(it))
        finally:
            log.append(("close",))

    return joint_reader


def _with_calibration(tmp_path):
    src = tmp_path / "arm7.json"
    src.write_text('{"shoulder_pan": {}}')
    return src, {"Calibration:": str(src), "Robot id": "arm7"}


def test_workspace_is_asked_in_cm_and_degrees_and_stored_in_metres(env):
    log: list[str] = []
    path = _run(env, {}, ask=scripted({**BASE, Q_RADIUS: "10,30", Q_ANGLE: "45", Q_Z: "2,25"}, log))
    ws = load_config(path).robot.workspace
    assert ws.radius == pytest.approx((0.10, 0.30))
    assert ws.angle == (-45.0, 45.0)  # one number turns that far both ways
    assert ws.z == pytest.approx((0.02, 0.25))
    assert not any(TEACH in p for p in log)  # no calibration: nothing to teach with


def test_workspace_defaults_are_the_so101_sector_in_cm(env):
    log: list = []
    _run(env, {}, ask=queued({k: [v] for k, v in BASE.items()}, log))
    assert _defaults(log, Q_RADIUS) == ["12,35"]
    assert _defaults(log, Q_ANGLE) == ["-60,60"]
    assert _defaults(log, Q_Z) == ["0,30"]


def test_workspace_explains_the_frame_before_the_questions(env):
    events: list[str] = []
    base = scripted(BASE)

    def ask(prompt, default=None):
        events.append("ask:" + prompt)
        return base(prompt, default)

    _run(env, {}, ask=ask, say=lambda s: events.append("say:" + s))
    intro = events.index("say:" + so101.WORKSPACE_INTRO)
    assert intro < next(i for i, e in enumerate(events) if e == "ask:" + Q_RADIUS)
    assert "turning axis" in so101.WORKSPACE_INTRO and "centimetres" in so101.WORKSPACE_INTRO


def test_workspace_bad_answers_are_asked_again(env):
    log: list = []
    said: list[str] = []
    path = _run(env, {}, say=said.append, ask=queued({**{k: [v] for k, v in BASE.items()},
                                                     Q_RADIUS: ["30,10", "abc", "10,30"],
                                                     Q_ANGLE: ["-200,0", ""]}, log))
    assert load_config(path).robot.workspace.radius == pytest.approx((0.10, 0.30))
    assert sum(Q_RADIUS in p for p, _ in log) == 3
    assert sum(Q_ANGLE in p for p, _ in log) == 2
    assert any("-180" in s for s in said)


def test_workspace_picture_is_reshown_after_every_answer(env):
    digests: list[str] = []

    def open_file(p):
        env["opened"].append(p)
        if p.name == "setup-workspace.png":
            digests.append(hashlib.sha256(p.read_bytes()).hexdigest())

    _run(env, {**BASE, Q_RADIUS: "10,30", Q_ANGLE: "-30,50", Q_Z: "5,20"}, open_file=open_file)
    assert len(digests) == 4  # before the questions, then after each of the three answers
    assert len(set(digests)) == 4  # each answer changed the picture


def _accent_pixels(img):
    return int(np.all(img == np.array(setup_wizard.ACCENT, np.uint8), axis=-1).sum())


def test_workspace_diagram_shades_the_sector_in_the_accent_and_shows_no_red():
    small = setup_wizard.workspace_diagram({"radius": (0.15, 0.20), "angle": (-10.0, 10.0),
                                            "z": (0.0, 0.10)})
    big = setup_wizard.workspace_diagram(dict(so101.DEFAULT_WORKSPACE))
    assert small.shape == big.shape and small.shape[1] > small.shape[0]  # landscape RGB
    assert small.dtype == np.uint8 and small.shape[2] == 3
    assert _accent_pixels(big) > 2 * _accent_pixels(small) > 0
    r, g, b = (big[..., i].astype(int) for i in range(3))
    assert not np.any((r > g + 60) & (r > b + 60))  # editorial palette: no red signal


def test_teach_proposes_the_sector_from_the_points_shown(env, tmp_path):
    src, calib = _with_calibration(tmp_path)
    log: list = []
    rlog: list = []
    said: list[str] = []
    path = _run(env, {}, say=said.append, joint_reader=_reader([NEAR, FAR_RIGHT, LOW_LEFT], rlog),
                ask=queued({**{k: [v] for k, v in BASE.items()}, **{k: [v] for k, v in calib.items()},
                            TEACH: ["t"], "Point": ["", "", "", "d"], "Use this workspace": ["y"]},
                           log))
    ws = load_config(path).robot.workspace
    assert ws.radius == pytest.approx((0.05, 0.36))  # rounded outwards to whole cm
    assert ws.angle == (-30.0, 40.0)
    assert ws.z == pytest.approx((0.0, 0.23))  # the low point is under the table: clamped to 0
    assert rlog == [("open", "/dev/ttyACM0", src), ("close",)]
    assert not any(Q_RADIUS in p for p, _ in log)  # accepted: no typing
    assert any("torque" in s.lower() for s in said)


def test_teach_needs_two_points(env, tmp_path):
    _, calib = _with_calibration(tmp_path)
    said: list[str] = []
    log: list = []
    path = _run(env, {}, say=said.append, joint_reader=_reader([NEAR, FAR_RIGHT], []),
                ask=queued({**{k: [v] for k, v in BASE.items()}, **{k: [v] for k, v in calib.items()},
                            TEACH: ["t"], "Point": ["", "d", "", "d"],
                            "Use this workspace": ["y"]}, log))
    assert sum("Point" in p for p, _ in log) == 4
    assert any("at least two points" in s for s in said)
    assert load_config(path).robot.workspace.angle == (-30.0, 0.0)


def test_teach_then_edit_starts_from_the_taught_numbers_even_after_going_back(env, tmp_path):
    _, calib = _with_calibration(tmp_path)
    log: list = []
    path = _run(env, {}, joint_reader=_reader([NEAR, FAR_RIGHT], []),
                ask=queued({**{k: [v] for k, v in BASE.items()}, **{k: [v] for k, v in calib.items()},
                            TEACH: ["", "t"], Q_RADIUS: ["10,30", ""], Q_ANGLE: ["", ""],
                            Q_Z: ["", "1,20"], "(a) Anthropic API or (l) local": ["b", "a"],
                            "Point": ["", "", "d"], "Use this workspace": ["n"]}, log))
    ws = load_config(path).robot.workspace
    assert _defaults(log, Q_RADIUS) == ["12,35", "21,36"]  # the taught numbers, not "10,30"
    assert ws.radius == pytest.approx((0.21, 0.36))
    assert ws.angle == (-30.0, 0.0)
    assert ws.z == pytest.approx((0.01, 0.20))


def test_teach_read_failure_is_reported_and_typing_still_works(env, tmp_path):
    _, calib = _with_calibration(tmp_path)

    @contextlib.contextmanager
    def broken(port, calibration_file):
        raise ConnectionError("no motors answer")
        yield  # pragma: no cover

    said: list[str] = []
    path = _run(env, {}, say=said.append, joint_reader=broken,
                ask=queued({**{k: [v] for k, v in BASE.items()}, **{k: [v] for k, v in calib.items()},
                            TEACH: ["t", ""], Q_RADIUS: ["10,30"]}, []))
    assert any("no motors answer" in s for s in said)
    assert load_config(path).robot.workspace.radius == pytest.approx((0.10, 0.30))


def test_b_during_teach_goes_back_and_releases_the_arm(env, tmp_path):
    _, calib = _with_calibration(tmp_path)
    rlog: list = []
    log: list = []
    _run(env, {}, joint_reader=_reader([NEAR], rlog),
         ask=queued({**{k: [v] for k, v in BASE.items()}, "Calibration:": [calib["Calibration:"]] * 2,
                     "Robot id": ["arm7"] * 2, TEACH: ["t", ""], "Point": ["b"]}, log))
    assert rlog[-1] == ("close",)
    assert sum("Calibration:" in p for p, _ in log) == 2  # b returned to the calibration step


def test_summary_shows_the_workspace_in_cm_and_degrees(env):
    said: list[str] = []
    _run(env, BASE, say=said.append)
    summary = next(s for s in said if s.startswith("Your answers:"))
    assert "12 to 35 cm from the turning axis, turn -60 to 60 deg, 0 to 30 cm above the table" in summary


def test_the_default_sector_is_reachable():
    from orah.kinematics import Kinematics, Pose, urdf_joint_limits

    kin, limits = Kinematics(), urdf_joint_limits()
    (r0, r1), (a0, a1), (z0, z1) = (so101.DEFAULT_WORKSPACE[k] for k in ("radius", "angle", "z"))
    seed = {**NEAR, "wrist_flex": 20.0}
    for r in (r0, r1):
        for a in (a0, 0.0, a1):
            for z in (z0 + 0.02, z1):  # 2 cm above the table: the tip keeps a margin
                xyz = (so101.PAN_AXIS_X_M + r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), z)
                kin.ik(Pose(xyz), seed, limits)  # raises if out of reach
