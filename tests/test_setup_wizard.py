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


def test_wizard_does_not_overwrite_existing_config_without_consent(env):
    env["config_path"].write_text("keep me")
    with pytest.raises(SystemExit):
        _run(env, {"follower arm": "1", "wrist camera": "", "overview camera": ""})
    assert env["config_path"].read_text() == "keep me"
