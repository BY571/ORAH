import json
from pathlib import Path

import pytest

from orah import setup_wizard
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
        "cameras": lambda: ["/dev/v4l/by-id/cam-a", "/dev/v4l/by-id/cam-b"],
        "camera_factory": lambda n, c: FakeCamera(n),
        "open_file": opened.append,
        "cache_dir": tmp_path / "cache",
        "say": lambda s: None,
        "daemon_running": lambda: False,
        "opened": opened,
    }


def _run(env, answers, **over):
    kw = {k: v for k, v in env.items() if k != "opened"}
    kw["ask"] = scripted(answers)
    kw.update(over)
    return setup_wizard.run(**kw)


def test_wizard_writes_loadable_config(env):
    path = _run(env, {"follower arm": "2", "wrist camera": "1", "overview camera": "2"})
    cfg = load_config(path)
    assert cfg.robot.port == "/dev/ttyACM1"
    assert cfg.robot.backend == "lerobot"
    assert cfg.cameras["wrist"].device == "/dev/v4l/by-id/cam-a"
    assert cfg.cameras["overview"].device == "/dev/v4l/by-id/cam-b"
    assert cfg.robot.workspace.x == (0.10, 0.40)
    assert cfg.default_agent == "claude"
    # a frame per camera was saved under the cache dir and opened in the viewer
    assert sorted(p.name for p in env["opened"]) == ["setup-overview.png", "setup-wrist.png"]
    assert all(p.is_file() and p.stat().st_size > 0 for p in env["opened"])


def test_wizard_rotation_is_reshown_and_saved(env):
    log: list[str] = []
    answers = iter(["n", "90", "y"])  # not upright -> rotate 90 -> accept
    base = scripted({"follower arm": "1", "wrist camera": "1", "overview camera": ""}, log)

    def ask(prompt, default=None):
        if "upright" in prompt or "Rotation" in prompt:
            return next(answers)
        return base(prompt, default)

    path = _run(env, {}, ask=ask)
    assert load_config(path).cameras["wrist"].rotation == 90
    assert len(env["opened"]) == 2  # shown again after the rotation changed


def test_wizard_imports_calibration_file(env, tmp_path):
    src = tmp_path / "mine.json"
    src.write_text(json.dumps({"shoulder_pan": {}}))
    path = _run(env, {"Calibration:": "i", "Path of the lerobot": str(src), "Robot id": "bob",
                      "follower arm": "1", "wrist camera": "", "overview camera": ""})
    cfg = load_config(path)
    target = cfg.robot.calibration_dir / "bob.json"
    assert cfg.robot.robot_id == "bob"
    assert target.read_text() == src.read_text()


def test_wizard_calibrate_prints_instructions_before_calling_lerobot(env):
    events: list[str] = []
    _run(
        env,
        {"Calibration:": "c", "follower arm": "1", "wrist camera": "", "overview camera": ""},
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

    path = _run(env, {"follower arm": "1", "wrist camera": "1", "overview camera": "2"},
                camera_factory=lambda n, c: Dead(n) if n == "wrist" else FakeCamera(n))
    assert list(load_config(path).cameras) == ["overview"]


def _boom(*a, **k):
    raise AssertionError("touched hardware or files before overwrite consent")


def test_wizard_asks_overwrite_first_and_touches_nothing_when_declined(env, tmp_path):
    env["config_path"].write_text("keep me")
    calib = tmp_path / "data" / "calibration" / "my_so101.json"
    calib.parent.mkdir(parents=True)
    calib.write_text("old calibration")
    env.update(serial_ports=_boom, cameras=_boom, camera_factory=_boom)
    with pytest.raises(SystemExit):
        _run(env, {"Overwrite": "n", "Calibration:": "c"}, calibrate=_boom)
    assert env["config_path"].read_text() == "keep me"
    assert calib.read_text() == "old calibration"


def test_wizard_existing_calibration_kept_unless_confirmed(env, tmp_path):
    src = tmp_path / "new.json"
    src.write_text("new")
    answers = {"Calibration:": "i", "Path of the lerobot": str(src),
               "follower arm": "1", "wrist camera": "", "overview camera": ""}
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
    _run(env, {"Calibration:": "c", "follower arm": "1", "wrist camera": "", "overview camera": ""},
         calibrate=_boom)


def test_wizard_config_is_validated_on_a_temp_file_and_swapped_atomically(env, monkeypatch):
    env["config_path"].write_text("keep me")
    seen = []
    real = setup_wizard.load_config

    def spy(path):
        seen.append(Path(path))
        return real(path)

    monkeypatch.setattr(setup_wizard, "load_config", spy)
    path = _run(env, {"Overwrite": "y", "follower arm": "1", "wrist camera": "", "overview camera": ""})
    assert seen and seen[0] != path and seen[0].parent == path.parent
    assert not seen[0].exists() and real(path).robot.port == "/dev/ttyACM0"


def test_wizard_config_failing_load_leaves_old_file_byte_identical(env, monkeypatch):
    from orah.config import ConfigError

    env["config_path"].write_bytes(b"old\xff bytes")

    def fail(path):
        raise ConfigError("nope")

    monkeypatch.setattr(setup_wizard, "load_config", fail)
    with pytest.raises(SystemExit):
        _run(env, {"Overwrite": "y", "follower arm": "1", "wrist camera": "", "overview camera": ""})
    assert env["config_path"].read_bytes() == b"old\xff bytes"
    assert [p.name for p in env["config_path"].parent.iterdir()] == ["config.yaml"]


def test_wizard_stops_when_orahd_is_running_before_touching_the_port(env):
    env.update(serial_ports=_boom, daemon_running=lambda: True)
    with pytest.raises(SystemExit) as exc:
        _run(env, {})
    assert "orahd" in str(exc.value)


def test_wizard_bad_rotation_reasks(env):
    answers = iter(["n", "45", "90", "y"])
    base = scripted({"follower arm": "1", "wrist camera": "1", "overview camera": ""})

    def ask(prompt, default=None):
        if "upright" in prompt or "Rotation" in prompt:
            return next(answers)
        return base(prompt, default)

    path = _run(env, {}, ask=ask)
    assert load_config(path).cameras["wrist"].rotation == 90
