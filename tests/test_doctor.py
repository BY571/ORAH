import json

import pytest
from conftest import DAEMON_HOME, daemon_config

from orah import doctor
from orah.backends.base import CameraError
from orah.backends.fake import FakeArm, FakeCamera
from orah.config import OrahConfig
from orah.doctor import HttpResult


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
    kw.setdefault("environ", {"K": "secret", "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o"})
    return {c.name: c for c in doctor.run_checks(cfg, **kw)}


def test_missing_key_of_a_built_in_agent_only_warns():
    checks = _run(_cfg(), environ={"K": "secret"})
    claude = checks["agent claude: ANTHROPIC_API_KEY set"]
    assert not claude.ok and claude.warning and ".env" in claude.detail
    assert not doctor.failed(list(checks.values()))


def test_missing_key_of_the_default_agent_fails():
    cfg = _cfg()
    cfg.default_agent = "claude"
    assert doctor.failed(list(_run(cfg, environ={"K": "secret"}).values()))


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
        return HttpResult(200, b'{"ok": true, "moving": false}')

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


LOCAL_AGENT = {"l": {"kind": "local", "provider": "openai_compat", "model": "m", "endpoint": "http://h:1/v1/"}}


def _models_server(ids, seen=None):
    def get(url, timeout):
        if seen is not None:
            seen.append(url)
        if url == "http://h:1/v1/models":
            data = [{"id": i, "object": "model"} for i in ids]
            return HttpResult(200, json.dumps({"object": "list", "data": data}).encode())
        raise ConnectionError("refused")

    return get


def test_doctor_local_model_listed_points_to_model_check():
    seen: list[str] = []
    checks = _run(_cfg(agents=LOCAL_AGENT), http_get=_models_server(["m", "x"], seen))
    assert checks["agent l: endpoint reachable"].ok
    c = checks["agent l: model listed"]
    assert c.ok and "orah model check l" in c.detail
    assert "http://h:1/v1/models" in seen


def test_doctor_local_model_missing_is_a_warning_naming_the_ids():
    checks = _run(_cfg(agents=LOCAL_AGENT), http_get=_models_server(["other"]))
    c = checks["agent l: model listed"]
    assert not c.ok and c.warning and "other" in c.detail
    assert not doctor.failed(list(checks.values()))


def test_doctor_local_unreachable_skips_the_model_check():
    checks = _run(_cfg(agents=LOCAL_AGENT))
    assert "agent l: model listed" not in checks
    assert "orah model check l" in checks["agent l: endpoint reachable"].detail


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


def _daemon(routes):
    def get(url, timeout):
        for suffix, result in routes.items():
            if url.endswith(suffix):
                return result
        raise ConnectionError("refused")

    return get


class _Boom(FakeCamera):
    def open(self):
        raise AssertionError("must not open a camera device while orahd runs")


def _arm_boom(rc):
    raise AssertionError("must not open the arm while orahd runs")


UP = HttpResult(200, b'{"ok": true, "moving": false}')


def test_doctor_cameras_checked_through_daemon_when_up():
    get = _daemon({"/health": UP, "/cameras": HttpResult(200, b'{"cameras": ["wrist", "overview"]}'),
                   "/wrist/frame": HttpResult(200, b"jpeg"),
                   "/overview/frame": HttpResult(503, b'{"camera": "overview", "error": "unplugged"}')})
    checks = _run(_cfg(), http_get=get, camera_factory=lambda n, c: _Boom(n), arm_factory=_arm_boom)
    assert checks["camera wrist grabs a frame"].ok
    c = checks["camera overview grabs a frame"]
    assert not c.ok and "unplugged" in c.detail


def test_doctor_camera_unknown_to_daemon_fails():
    get = _daemon({"/health": UP, "/cameras": HttpResult(200, b'{"cameras": ["wrist"]}'),
                   "/wrist/frame": HttpResult(200, b"jpeg")})
    checks = _run(_cfg(), http_get=get, camera_factory=lambda n, c: _Boom(n))
    assert not checks["camera overview grabs a frame"].ok


def test_doctor_daemon_403_means_present_and_detail_is_shown():
    refusal = HttpResult(403, b'{"detail": "refused: Host \'x\' is not localhost"}')
    checks = _run(_cfg(), http_get=_daemon({"/health": refusal}), arm_factory=_arm_boom,
                  camera_factory=lambda n, c: _Boom(n))
    c = checks["arm connects"]
    assert "403" in c.detail and "refused: Host" in c.detail
    assert "not checked" in checks["camera wrist grabs a frame"].detail


def test_doctor_health_ok_false_is_not_healthy():
    bad = HttpResult(200, b'{"ok": false}')
    checks = _run(_cfg(), http_get=_daemon({"/health": bad}), arm_factory=_arm_boom)
    c = checks["arm connects"]
    assert not c.ok and not c.warning and "ok=False" in c.detail


def test_doctor_foreign_service_on_port_is_not_the_daemon():
    other = HttpResult(200, b"<html>hello</html>")
    checks = _run(_cfg(), http_get=_daemon({"/health": other}))
    assert checks["arm connects"].ok and "read 6 joints" in checks["arm connects"].detail


def test_doctor_camera_unexpected_exception_is_a_failed_check():
    class Weird(FakeCamera):
        def grab(self):
            raise ValueError("bad fourcc")

    checks = _run(_cfg(), camera_factory=lambda n, c: Weird(n))
    assert not checks["camera wrist grabs a frame"].ok
