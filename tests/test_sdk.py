import socket
import threading
import time

import numpy as np
import pytest
import uvicorn
from conftest import DAEMON_HOME, daemon_config

from orah import Cameras, MoveResult, OrahError, Robot
from orah.backends.fake import FakeArm, FakeCamera
from orah.daemon.app import create_app


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live(tmp_path):
    """Real uvicorn on a free port, heartbeat timeout 0.2 s. Yields (url, app)."""
    arm = FakeArm(initial=DAEMON_HOME)
    arm.connect()
    cfg = daemon_config()
    cfg.daemon.heartbeat_timeout_s = 0.2
    app = create_app(
        cfg, arm=arm, cameras={"wrist": FakeCamera("wrist"), "overview": FakeCamera("overview")},
        runs_dir=tmp_path / "runs", tick_s=0.005,
    )
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    while not server.started:
        time.sleep(0.01)
    yield f"http://127.0.0.1:{port}", app
    server.should_exit = True
    t.join(5)


def test_sdk_move_to_and_state(live):
    url, _ = live
    robot = Robot(url, heartbeat_timeout_s=0.2)
    s = robot.state()
    assert set(s["joints"]) == set(DAEMON_HOME)
    assert s["stop_latched"] is False
    assert robot.joints() == s["joints"]
    pose = robot.ee_pose()
    target = (pose.xyz[0], pose.xyz[1], pose.xyz[2] + 0.02)
    r = robot.move_to(*target)
    assert isinstance(r, MoveResult) and r.status == "done", r
    assert robot.ee_pose().xyz[2] == pytest.approx(target[2], abs=0.005)
    assert robot.move_joints(shoulder_pan=10.0).status == "done"
    assert robot.joints()["shoulder_pan"] == pytest.approx(10.0, abs=0.5)
    assert robot.move_delta(dz=0.01).status == "done"
    assert robot.gripper(50).status == "done"
    assert robot.open_gripper().status == "done"
    assert robot.close_gripper().status == "done"
    assert robot.home().status == "done"
    assert robot.relax() is None


def test_sdk_heartbeat_keeps_long_move_alive(live):
    url, _ = live
    robot = Robot(url, heartbeat_timeout_s=0.2)
    t0 = time.monotonic()
    r = robot.move_joints(shoulder_pan=60.0)  # 60 deg at 60 dps ~ 1 s, 5x the watchdog
    assert time.monotonic() - t0 > 0.6
    assert r.status == "done", r


def test_sdk_without_heartbeat_trips_watchdog(live):
    url, _ = live
    robot = Robot(url, heartbeat_timeout_s=1000.0)  # first beat far too late
    robot._health_timeout = lambda: None  # no /health value: fallback applies
    r = robot.move_joints(shoulder_pan=60.0)
    assert r.status == "watchdog"


def test_sdk_stop_returns_stopped_and_resume(live):
    url, _ = live
    robot, other = Robot(url, heartbeat_timeout_s=0.2), Robot(url)
    out = {}
    th = threading.Thread(target=lambda: out.update(r=robot.move_joints(shoulder_pan=60.0)))
    th.start()
    time.sleep(0.3)
    other.stop()
    th.join(5)
    assert out["r"].status == "stopped"
    s = robot.state()
    assert s["stop_latched"] is True
    assert robot.move_joints(shoulder_pan=0.0).status == "stopped"  # latched, not raised
    robot.resume()
    assert robot.state()["stop_latched"] is False
    assert robot.move_joints(shoulder_pan=0.0).status == "done"


def test_sdk_rejected_does_not_raise(live):
    url, _ = live
    r = Robot(url).move_to(5.0, 5.0, 5.0)
    assert r.status == "rejected" and r.reason


def test_sdk_grab_returns_rgb_array(live):
    url, _ = live
    cams = Cameras(url)
    assert set(cams.names()) == {"wrist", "overview"}
    img = cams.grab("wrist")
    assert isinstance(img, np.ndarray) and img.dtype == np.uint8
    assert img.ndim == 3 and img.shape[2] == 3
    allc = cams.grab_all()
    assert set(allc) == {"wrist", "overview"}
    with pytest.raises(OrahError, match="nope"):
        cams.grab("nope")


def test_sdk_grab_is_rgb_not_bgr(live):
    url, app = live
    app.state.cameras["wrist"].grab = lambda: np.tile(
        np.array([255, 0, 0], np.uint8), (32, 32, 1)
    )
    img = Cameras(url).grab("wrist")
    assert img[16, 16, 0] > 200 and img[16, 16, 2] < 60  # red stays red through JPEG


def test_sdk_camera_failure_names_camera(live):
    url, app = live

    def boom():
        raise RuntimeError("unplugged")

    app.state.cameras["wrist"].grab = boom
    cams = Cameras(url)
    with pytest.raises(OrahError, match="wrist.*unplugged"):
        cams.grab("wrist")
    assert cams.grab("overview").ndim == 3


def test_sdk_sends_run_header(live, tmp_path):
    url, app = live
    run_id = app.state.runs.start_run("t", "a", "c")
    robot = Robot(url)
    assert robot.run_id is None
    robot.run_id = run_id
    robot.move_joints(shoulder_pan=5.0)
    cams = Cameras(url, run_id=run_id)
    cams.grab("wrist")
    log = (tmp_path / "runs" / run_id / "events.jsonl").read_text()
    assert "/move/joints" in log and "/cameras/wrist/frame" in log
    assert Robot(url, run_id="r").run_id == "r"


def test_sdk_run_id_env(monkeypatch):
    monkeypatch.setenv("ORAH_RUN_ID", "envrun")
    assert Robot("http://127.0.0.1:1").run_id == "envrun"
    assert Cameras("http://127.0.0.1:1").run_id == "envrun"


def test_sdk_url_from_env(monkeypatch):
    monkeypatch.setenv("ORAH_URL", "http://127.0.0.1:4321")
    assert Robot()._http.base_url == "http://127.0.0.1:4321"


def test_daemon_down_raises_orah_error():
    url = f"http://127.0.0.1:{_free_port()}"
    with pytest.raises(OrahError, match="orahd"):
        Robot(url).state()
    with pytest.raises(OrahError, match="orahd"):
        Robot(url).move_joints(shoulder_pan=1.0)
    with pytest.raises(OrahError, match="orahd"):
        Cameras(url).names()


def test_sdk_bad_joint_name_is_rejected(live):
    url, _ = live
    assert Robot(url).move_joints(bogus=1.0).status == "rejected"


def test_sdk_learns_heartbeat_timeout_from_health(live):
    url, _ = live  # daemon timeout 0.2; SDK fallback would be 1.0 and trip the watchdog
    robot = Robot(url)
    r = robot.move_joints(shoulder_pan=60.0)
    assert r.status == "done", r
    assert robot._http.get("/health").json()["heartbeat_timeout_s"] == 0.2


def test_sdk_fallback_when_health_lacks_field(live):
    url, _ = live
    robot = Robot(url, heartbeat_timeout_s=0.3)
    robot._health_timeout = lambda: None
    assert robot._heartbeat_interval() == pytest.approx(0.1)


def test_sdk_speed_is_keyword_only(live):
    url, _ = live
    with pytest.raises(TypeError):
        Robot(url).move_joints(2.0, shoulder_pan=1.0)


@pytest.mark.parametrize("call", [
    lambda r: r.move_joints(shoulder_pan=float("nan")),
    lambda r: r.move_to(float("inf"), 0, 0),
    lambda r: r.move_delta(dz=float("nan")),
    lambda r: r.gripper(float("inf")),
    lambda r: r.move_joints(speed=float("nan"), shoulder_pan=1.0),
])
def test_sdk_non_finite_rejected_without_daemon_call(call):
    robot = Robot("http://127.0.0.1:1")  # unreachable: any call would raise OrahError
    res = call(robot)
    assert res.status == "rejected" and "non-finite" in res.reason


def test_sdk_partial_rpy_is_value_error():
    with pytest.raises(ValueError):
        Robot("http://127.0.0.1:1").move_to(0, 0, 0, roll=0.0)


def test_sdk_malformed_responses_raise_orah_error(live):
    url, _ = live
    robot = Robot(url)
    robot._http.close()
    import httpx

    def handler(request):
        if request.url.path == "/cameras":
            return httpx.Response(200, text="not json")
        if request.url.path == "/state":
            return httpx.Response(200, json={"weird": 1})
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"nostatus": 1})

    transport = httpx.MockTransport(handler)
    robot._http = httpx.Client(base_url=url, transport=transport)
    cams = Cameras(url)
    cams._http = httpx.Client(base_url=url, transport=transport)
    with pytest.raises(OrahError):
        cams.names()
    with pytest.raises(OrahError):
        robot.joints()
    with pytest.raises(OrahError):
        robot.ee_pose()
    with pytest.raises(OrahError):
        robot.home()


def test_sdk_context_managers_close(live):
    url, _ = live
    with Robot(url) as r:
        r.state()
    assert r._http.is_closed
    with Cameras(url) as c:
        c.names()
    assert c._http.is_closed


def test_sdk_resume_refused_for_agent_clients(live):
    url, app = live
    Robot(url, client="cli").stop()
    with pytest.raises(OrahError, match="only the operator can resume"):
        Robot(url, client="code").resume()
    assert app.state.ctl.stop_latched
    Robot(url, client="cli").resume()
    assert not app.state.ctl.stop_latched


def test_robot_start_and_end_run(live_daemon):
    url, app = live_daemon
    r = Robot(url, client="mcp")
    run_id = r.start_run("pick")
    assert r.run_id == run_id and app.state.runs.active_run() == run_id
    assert r.end_run({"solved": True, "note": "ok"}) is True
    assert r.run_id is None and app.state.runs.active_run() is None
    r.run_id = run_id  # a second end (another client already ended it) keeps the verdict
    assert r.end_run({"solved": False}) is False
    assert r.run_id is None
    assert app.state.runs.runs_dir.joinpath(run_id, "verdict.json").read_text().count("true")
    with pytest.raises(OrahError):
        r.end_run({"solved": True})
