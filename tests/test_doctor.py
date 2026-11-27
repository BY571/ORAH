import pytest

from orah import doctor
from orah.backends.base import CameraError
from orah.backends.fake import FakeArm, FakeCamera
from orah.config import OrahConfig

DAEMON_HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -50.0,
    "elbow_flex": 50.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}


def daemon_config(**robot_over) -> OrahConfig:
    robot = {
        "backend": "fake",
        "port": "/dev/ttyFAKE0",
        "robot_id": "test",
        "workspace": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)},
        "home": DAEMON_HOME,
    }
    robot.update(robot_over)
    return OrahConfig.model_validate(
        {
            "agents": {"a": {"kind": "api", "provider": "anthropic", "model": "m", "key_env": "K"}},
            "default_agent": "a",
            "robot": robot,
            "cameras": {},
        }
    )


def _cfg(cameras=None, agents=None, **robot) -> OrahConfig:
    base = daemon_config(**robot).model_dump(mode="json")
    base["cameras"] = cameras if cameras is not None else {
        "wrist": {"backend": "fake", "device": "x"},
        "overview": {"backend": "fake", "device": "y"},
    }
    if agents is not None:
        base["agents"] = agents
        base["default_agent"] = next(iter(agents))
    return OrahConfig.model_validate(base)


def _no_daemon(url, timeout):
    raise ConnectionError("refused")


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))


def _run(cfg, **kw):
    kw.setdefault("arm_factory", lambda rc: FakeArm(initial=DAEMON_HOME))
    kw.setdefault("camera_factory", lambda n, c: FakeCamera(n))
    kw.setdefault("http_get", _no_daemon)
    kw.setdefault("environ", {"K": "secret"})
    return {c.name: c for c in doctor.run_checks(cfg, **kw)}


def test_doctor_all_ok_with_fakes():
    checks = _run(_cfg())
    assert all(c.ok for c in checks.values()), [c for c in checks.values() if not c.ok]
    assert not doctor.failed(list(checks.values()))
    assert "arm connects" in checks and "camera wrist grabs a frame" in checks


def test_doctor_reports_missing_key_env():
    checks = _run(_cfg(), environ={})
    c = checks["agent a: K set"]
    assert not c.ok and not c.warning and "K" in c.detail
    assert doctor.failed(list(checks.values()))


def test_doctor_broken_camera_fails():
    class Broken(FakeCamera):
        def grab(self):
            raise CameraError("no frame")

    checks = _run(_cfg(), camera_factory=lambda n, c: Broken(n) if n == "wrist" else FakeCamera(n))
    assert not checks["camera wrist grabs a frame"].ok
    assert checks["camera overview grabs a frame"].ok
    assert doctor.failed(list(checks.values()))


def test_doctor_arm_does_not_move_and_disconnects():
    arm = FakeArm(initial=DAEMON_HOME)
    checks = _run(_cfg(), arm_factory=lambda rc: arm)
    assert checks["arm connects"].ok
    assert arm.history == [] and arm.connected is False and arm.torque is False


def test_doctor_arm_connect_failure_names_port():
    arm = FakeArm(fail_connect=True)
    checks = _run(_cfg(), arm_factory=lambda rc: arm)
    assert not checks["arm connects"].ok and "serial port" in checks["arm connects"].detail


def test_doctor_uses_health_when_daemon_running():
    seen = []

    def get(url, timeout):
        seen.append(url)
        return 200

    cfg = _cfg()
    checks = _run(cfg, http_get=get, arm_factory=lambda rc: FakeArm(initial=DAEMON_HOME))
    assert seen[0] == "http://127.0.0.1:8765/health"
    assert checks["arm connects"].ok and "orahd is running" in checks["arm connects"].detail

    connects = []

    class Spy(FakeArm):
        def connect(self):
            connects.append(1)
            super().connect()

    _run(cfg, http_get=get, arm_factory=lambda rc: Spy(initial=DAEMON_HOME))
    assert connects == []


def test_doctor_home_outside_envelope_fails():
    cfg = _cfg(home={**DAEMON_HOME, "shoulder_lift": -50.0, "elbow_flex": 120.0})
    c = _run(cfg)["home pose inside envelope"]
    assert not c.ok and "m <" in c.detail


def test_doctor_local_endpoint_unreachable_is_warning_only():
    agents = {"l": {"kind": "local", "provider": "openai_compat", "model": "m", "endpoint": "http://h:1/v1"}}
    checks = _run(_cfg(agents=agents))
    c = checks["agent l: endpoint reachable"]
    assert not c.ok and c.warning
    assert not doctor.failed(list(checks.values()))


def test_doctor_lerobot_missing_port_and_calibration(tmp_path):
    cfg = _cfg(backend="lerobot", port=str(tmp_path / "nope"), calibration_dir=str(tmp_path / "cal"))
    checks = _run(cfg)
    assert not checks["arm port exists"].ok
    assert not checks["calibration present"].ok
    (tmp_path / "cal").mkdir()
    (tmp_path / "cal" / "test.json").write_text("{}")
    assert _run(cfg)["calibration present"].ok


def test_doctor_library_dir_unwritable(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("ORAH_DATA_DIR", str(blocker))
    assert not _run(_cfg())["library dir writable"].ok


def test_cli_doctor_exit_codes(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from orah.cli import app

    monkeypatch.setenv("K", "x")
    runner = CliRunner()
    missing = runner.invoke(app, ["doctor", "--config", str(tmp_path / "none.yaml")])
    assert missing.exit_code == 1 and "FAIL" in missing.output and "config valid" in missing.output

    import yaml

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(_cfg().model_dump(mode="json")))
    ok = runner.invoke(app, ["doctor", "--config", str(cfg)])
    assert ok.exit_code == 0, ok.output
    monkeypatch.delenv("K")
    bad = runner.invoke(app, ["doctor", "--config", str(cfg)])
    assert bad.exit_code == 1
