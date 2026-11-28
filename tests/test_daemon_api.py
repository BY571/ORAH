import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time

import cv2
import httpx
import numpy as np
import pytest
import uvicorn
import yaml
from conftest import DAEMON_HOME, daemon_config

from orah.backends.fake import FakeArm, FakeCamera
from orah.daemon.app import create_app

FAR = {"shoulder_pan": 90.0}  # 1.5 s at 60 deg/s: long enough to interrupt
NEAR = {"shoulder_pan": 3.0}


def _events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _run_dir(client, run_id):
    return client.app.state.runs.runs_dir / run_id


def _session_events(client):
    files = list((client.app.state.runs.runs_dir / "session").glob("*.jsonl"))
    return [e for f in files if not f.name.startswith("state") for e in _events(f)]


def _start_run(client):
    r = client.post("/runs", json={"task": "t", "agent": "a", "client": "test"})
    assert r.status_code == 200
    return r.json()["run_id"]


class SignalArm(FakeArm):
    """FakeArm that sets an Event on its first write, so a test knows motion has started."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.first_write = threading.Event()

    def write_joints(self, target):
        super().write_joints(target)
        self.first_write.set()


# ---- basics -----------------------------------------------------------------------------


def test_health(daemon_client):
    r = daemon_client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"ok": True, "moving": False, "heartbeat_timeout_s": 5.0}


def test_state(daemon_client):
    s = daemon_client.get("/state").json()
    assert s["joints"] == DAEMON_HOME
    assert s["moving"] is False and s["torque"] is True
    assert len(s["ee_pose"]["xyz"]) == 3
    assert s["stop_latched"] is False and s["stop_reason"] is None


def test_cameras_list(daemon_client):
    assert daemon_client.get("/cameras").json() == {"cameras": ["wrist", "overview"]}


# ---- moves --------------------------------------------------------------------------------


def test_move_joints_roundtrip(daemon_client):
    r = daemon_client.post("/move/joints", json={"joints": NEAR, "speed_scale": 1.0})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "done" and body["reason"] == ""
    assert body["final_joints"]["shoulder_pan"] == pytest.approx(3.0)
    # the reached tip is reported, and it is the forward kinematics of the final joints
    from orah.kinematics import Kinematics
    want = Kinematics().fk(body["final_joints"]).xyz
    assert body["tip_xyz"] == pytest.approx(list(want), abs=1e-4)
    assert daemon_client.app.state.arm.read_joints()["shoulder_pan"] == pytest.approx(3.0)


def test_rejected_move_returns_reason(daemon_client):
    arm = daemon_client.app.state.arm
    before = len(arm.history)
    r = daemon_client.post("/move/joints", json={"joints": {"shoulder_pan": 500.0}})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "rejected"
    assert "shoulder_pan" in body["reason"] and "outside limits" in body["reason"]
    assert body["final_joints"] == DAEMON_HOME
    assert len(arm.history) == before  # nothing written


def test_gripper_home_delta_ee(daemon_client):
    c = daemon_client
    assert c.post("/gripper", json={"opening": 40}).json()["status"] == "done"
    assert c.app.state.arm.read_joints()["gripper"] == pytest.approx(40.0)
    home = c.post("/home").json()
    assert home["status"] == "done"
    assert home["final_joints"]["shoulder_lift"] == pytest.approx(-50.0)

    xyz = c.get("/state").json()["ee_pose"]["xyz"]
    d = c.post("/move/delta", json={"dxyz": [0.0, 0.0, 0.01]}).json()
    assert d["status"] == "done", d["reason"]
    new = c.get("/state").json()["ee_pose"]["xyz"]
    assert new[2] == pytest.approx(xyz[2] + 0.01, abs=2e-3)

    target = [new[0], new[1], new[2] - 0.01]
    e = c.post("/move/ee", json={"xyz": target, "speed_scale": 0.5}).json()
    assert e["status"] == "done", e["reason"]
    assert c.get("/state").json()["ee_pose"]["xyz"] == pytest.approx(target, abs=2e-3)


def test_bad_move_body_is_422(daemon_client):
    assert daemon_client.post("/move/joints", json={"speed_scale": 1.0}).status_code == 422


# ---- stop from a second client (Review Focus 1) --------------------------------------------


@contextlib.contextmanager
def _serve(app):
    """Run the app in a real uvicorn server on a free port, so requests truly overlap."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "uvicorn did not start"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        t.join(10)


def test_stop_during_move_returns_stopped(tmp_path):
    arm = SignalArm(initial=DAEMON_HOME)
    arm.connect()
    app = create_app(daemon_config(), arm=arm, cameras={}, runs_dir=tmp_path, tick_s=0.005)
    with _serve(app) as base:
        box = {}

        def agent():  # first client: the agent's blocking move
            with httpx.Client(base_url=base, timeout=10) as c:
                box["move"] = c.post("/move/joints", json={"joints": FAR})

        t = threading.Thread(target=agent, daemon=True)
        t0 = time.monotonic()
        t.start()
        assert arm.first_write.wait(5), "move never started"
        with httpx.Client(base_url=base, timeout=10) as operator:  # second client
            assert operator.get("/health").json()["moving"] is True
            stop = operator.post("/stop", headers={"X-Orah-Client": "cli"})
            assert stop.json() == {"ok": True, "stop_id": 1, "already_latched": False,
                                 "latched_by": None}
        t.join(5)
        elapsed = time.monotonic() - t0
        assert not t.is_alive()
        body = box["move"].json()
        assert body["status"] == "stopped"
        assert "holds" in body["reason"]
        assert elapsed < 1.0  # the full move takes 1.5 s
        pan = arm.read_joints()["shoulder_pan"]
        assert 0.0 < pan < 60.0
        assert arm.torque is True  # holds with torque on
        with httpx.Client(base_url=base, timeout=10) as c:
            assert c.get("/health").json()["moving"] is False


def test_stop_latches_until_resume(daemon_client):
    c = daemon_client
    assert c.post("/stop").json() == {"ok": True, "stop_id": 1, "already_latched": False,
                                 "latched_by": None}
    s = c.get("/state").json()
    assert s["stop_latched"] is True and "resume" in s["stop_reason"]
    r = c.post("/move/joints", json={"joints": NEAR}).json()
    assert r["status"] == "stopped" and "latched" in r["reason"]
    assert c.post("/resume").json() == {"ok": True, "resumed": True}
    assert c.get("/state").json()["stop_latched"] is False
    assert c.post("/move/joints", json={"joints": NEAR}).json()["status"] == "done"


def test_new_run_auto_resumes(daemon_client):
    c = daemon_client
    c.post("/stop")
    _start_run(c)
    assert c.get("/state").json()["stop_latched"] is False
    assert c.post("/move/joints", json={"joints": NEAR}).json()["status"] == "done"


@pytest.mark.parametrize("client", ["code-session", "code", "agent", "mcp"])
def test_agent_client_cannot_start_a_run_over_an_operator_stop(daemon_client, client):
    c = daemon_client
    c.post("/stop", headers={"X-Orah-Client": "cli"})
    r = c.post("/runs", json={"task": "t", "agent": "a", "client": client},
               headers={"X-Orah-Client": client})
    assert r.status_code == 409
    assert r.json()["detail"] == "the arm is stopped (by cli); the operator must resume"
    assert c.get("/state").json()["stop_latched"] is True
    assert not list((c.app.state.runs.runs_dir).glob("*/meta.json"))  # no run was opened


@pytest.mark.parametrize("client", ["cli", "dashboard", "sdk"])
def test_operator_client_run_start_auto_resumes(daemon_client, client):
    c = daemon_client
    c.post("/stop", headers={"X-Orah-Client": "cli"})
    r = c.post("/runs", json={"task": "t", "agent": "a", "client": client},
               headers={"X-Orah-Client": client})
    assert r.status_code == 200
    assert c.get("/state").json()["stop_latched"] is False


def test_backend_error_mid_move_is_a_move_result_not_500(daemon_factory):
    class Flaky(FakeArm):
        n = 0

        def write_joints(self, target):
            Flaky.n += 1
            if Flaky.n == 3:
                raise OSError("serial write failed")
            super().write_joints(target)

    arm = Flaky(initial=DAEMON_HOME)
    arm.connect()
    c = daemon_factory(arm=arm)
    r = c.post("/move/joints", json={"joints": {"shoulder_pan": 30.0}})
    assert r.status_code == 200
    assert r.json()["status"] == "error" and "serial write failed" in r.json()["reason"]


def test_backend_read_failure_before_a_move_is_a_move_result_not_500(daemon_factory):
    class DropsReads(FakeArm):
        fail = False

        def read_joints(self):
            if DropsReads.fail:
                raise OSError("serial read failed")
            return super().read_joints()

    arm = DropsReads(initial=DAEMON_HOME)
    arm.connect()
    c = daemon_factory(arm=arm)
    DropsReads.fail = True
    r = c.post("/move/joints", json={"joints": {"shoulder_pan": 30.0}})
    assert r.status_code == 200
    assert r.json()["status"] == "error" and "serial read failed" in r.json()["reason"]


def test_second_end_of_a_run_is_409_and_keeps_the_verdict(daemon_client):
    c = daemon_client
    run_id = _start_run(c)
    assert c.post(f"/runs/{run_id}/end", json={"verdict": {"solved": True}}).status_code == 200
    r = c.post(f"/runs/{run_id}/end", json={"verdict": {"solved": False}})
    assert r.status_code == 409 and "already ended" in r.json()["detail"]
    verdict = json.loads((c.app.state.runs.runs_dir / run_id / "verdict.json").read_text())
    assert verdict == {"solved": True}


def test_shutdown_ends_the_active_run(tmp_path):
    arm = FakeArm(initial=DAEMON_HOME)
    arm.connect()
    app = create_app(daemon_config(), arm=arm, cameras={}, runs_dir=tmp_path / "runs",
                     tick_s=0.005)
    run_id = app.state.runs.start_run("t", "a", "cli")
    app.state.shutdown()
    meta = json.loads((tmp_path / "runs" / run_id / "meta.json").read_text())
    assert "ended" in meta
    assert meta["verdict"] == {"solved": None, "note": "orahd shut down"}


def test_relax_and_heartbeat(daemon_client):
    c = daemon_client
    assert c.post("/heartbeat").json() == {"ok": True}
    assert c.post("/relax").json() == {"ok": True}
    s = c.get("/state").json()
    assert s["torque"] is False and s["stop_latched"] is True


# ---- cameras (Review Focus 2) ---------------------------------------------------------------


def test_frame_is_jpeg(daemon_client):
    c = daemon_client
    run_id = _start_run(c)
    r = c.get("/cameras/wrist/frame", headers={"X-Orah-Run": run_id})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/jpeg"
    img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (480, 640, 3)
    frames = list((_run_dir(c, run_id) / "frames").glob("*_wrist.jpg"))
    assert len(frames) == 1 and frames[0].read_bytes() == r.content
    kinds = [e["kind"] for e in _events(_run_dir(c, run_id) / "events.jsonl")]
    assert "frame" in kinds


def test_frame_without_run_goes_to_session(daemon_client):
    c = daemon_client
    assert c.get("/cameras/overview/frame").status_code == 200
    root = c.app.state.runs.runs_dir
    assert len(list((root / "session" / "frames").glob("*_overview.jpg"))) == 1


def test_unknown_camera_404(daemon_client):
    r = daemon_client.get("/cameras/nope/frame")
    assert r.status_code == 404
    assert "nope" in r.json()["detail"]


def test_broken_camera_503_others_ok(daemon_factory):
    cams = {
        "wrist": FakeCamera("wrist", fail_after=1),  # unplugged mid run
        "busy": FakeCamera("busy", fail_open=True),  # held by another program at start
        "overview": FakeCamera("overview"),
    }
    c = daemon_factory(cameras=cams)
    assert c.get("/cameras").json() == {"cameras": ["wrist", "busy", "overview"]}
    assert c.get("/cameras/wrist/frame").status_code == 200
    for name in ("wrist", "busy"):
        r = c.get(f"/cameras/{name}/frame")
        assert r.status_code == 503
        body = r.json()
        assert body["camera"] == name and name in body["error"]
    assert c.get("/cameras/overview/frame").status_code == 200
    assert c.get("/health").json()["ok"] is True
    assert c.post("/move/joints", json={"joints": NEAR}).json()["status"] == "done"


# ---- logging and run ids --------------------------------------------------------------------


def test_requests_logged_with_run_header(daemon_client):
    c = daemon_client
    run_id = _start_run(c)
    h = {"X-Orah-Run": run_id, "X-Orah-Client": "sdk"}
    c.post("/move/joints", json={"joints": NEAR}, headers=h)
    c.get("/state", headers=h)
    evs = _events(_run_dir(c, run_id) / "events.jsonl")
    reqs = [e["payload"] for e in evs if e["kind"] == "request"]
    assert [(r["method"], r["path"]) for r in reqs] == [
        ("POST", "/runs"), ("POST", "/move/joints"), ("GET", "/state")
    ]  # the run start is logged inside the new run
    assert all(r["client"] == "sdk" for r in reqs[1:])
    assert reqs[1]["body"] == {"joints": NEAR}
    moves = [e["payload"] for e in evs if e["kind"] == "move"]
    assert moves[0]["result"]["status"] == "done"
    assert not any(e["payload"].get("path") == "/move/joints" for e in _session_events(c))


def test_requests_without_run_header_go_to_session(daemon_client):
    daemon_client.get("/health", headers={"X-Orah-Client": "cli"})
    reqs = [e["payload"] for e in _session_events(daemon_client) if e["kind"] == "request"]
    assert {"method": "GET", "path": "/health", "client": "cli", "body": None} in reqs


@pytest.mark.parametrize("bad", ["../etc", "20260101-000000-abcdef"])
def test_bad_run_header_is_400_and_does_not_move(daemon_client, bad):
    c = daemon_client
    arm = c.app.state.arm
    before = len(arm.history)
    r = c.post("/move/joints", json={"joints": NEAR}, headers={"X-Orah-Run": bad})
    assert r.status_code == 400
    assert "run id" in r.json()["detail"]
    assert len(arm.history) == before
    assert c.get("/cameras/wrist/frame", headers={"X-Orah-Run": bad}).status_code == 400


@pytest.mark.parametrize("path", ["end", "verdict"])
def test_bad_run_id_in_path_is_400(daemon_client, path):
    r = daemon_client.post(f"/runs/20260101-000000-abcdef/{path}", json={"verdict": {"ok": 1}})
    assert r.status_code == 400
    assert "unknown run id" in r.json()["detail"]


def test_events_endpoint(daemon_client):
    c = daemon_client
    run_id = _start_run(c)
    r = c.post(
        "/events", json={"kind": "code", "payload": {"src": "print(1)"}},
        headers={"X-Orah-Run": run_id},
    )
    assert r.json() == {"ok": True}
    evs = _events(_run_dir(c, run_id) / "events.jsonl")
    assert {"src": "print(1)"} in [e["payload"] for e in evs if e["kind"] == "client.code"]
    assert not any(e["kind"] == "code" for e in evs)  # clients cannot forge daemon kinds


def test_run_end_and_verdict(daemon_client):
    c = daemon_client
    run_id = _start_run(c)
    meta = json.loads((_run_dir(c, run_id) / "meta.json").read_text())
    assert meta["task"] == "t" and meta["agent"] == "a" and meta["client"] == "test"
    v = {"success": True, "by": "human"}
    assert c.post(f"/runs/{run_id}/verdict", json={"verdict": v}).json() == {"ok": True}
    assert json.loads((_run_dir(c, run_id) / "verdict.json").read_text()) == v
    assert c.post(f"/runs/{run_id}/end", json={}).json() == {"ok": True}
    meta = json.loads((_run_dir(c, run_id) / "meta.json").read_text())
    assert "ended" in meta


# ---- orahd entry point ----------------------------------------------------------------------


def _write_config(tmp_path):
    cfg = daemon_config().model_dump(mode="json")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_orahd_exits_2_when_port_busy(tmp_path, monkeypatch, capsys):
    from orah.daemon import main as daemon_main

    monkeypatch.setenv("ORAH_FAKE_FAIL_CONNECT", "1")
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))
    served = []
    monkeypatch.setattr(daemon_main, "serve", lambda *a, **k: served.append(a))
    with pytest.raises(SystemExit) as exc:
        daemon_main.main(["--config", str(_write_config(tmp_path))])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "orahd: cannot open arm on /dev/ttyFAKE0" in err
    assert "lerobot teleop" in err
    assert "Traceback" not in err
    assert served == []


def test_orahd_serves_then_stops_and_disconnects(tmp_path, monkeypatch):
    from orah.daemon import main as daemon_main

    monkeypatch.delenv("ORAH_FAKE_FAIL_CONNECT", raising=False)
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))
    seen = {}

    def fake_serve(app, host, port):
        seen.update(app=app, host=host, port=port)
        arm = app.state.arm
        assert arm.connected and arm.torque
        assert app.state.ctl.stop_latched is False

    monkeypatch.setattr(daemon_main, "serve", fake_serve)
    daemon_main.main(["--config", str(_write_config(tmp_path)), "--port", "9999"])
    assert seen["host"] == "127.0.0.1" and seen["port"] == 9999
    state = seen["app"].state
    assert state.arm.connected is False
    assert state.ctl.stop_latched is True  # shutdown stopped (and holds) before disconnect
    assert state.arm.torque is True  # shutdown never relaxes the arm
    assert state.runs.runs_dir == tmp_path / "data" / "runs"


def test_orahd_signal_stops_motion_before_graceful_shutdown(tmp_path):
    from orah.daemon.main import _Server

    arm = SignalArm(initial=DAEMON_HOME)
    arm.connect()
    app = create_app(daemon_config(), arm=arm, cameras={}, runs_dir=tmp_path, tick_s=0.005)
    ctl = app.state.ctl
    box = {}
    t = threading.Thread(target=lambda: box.update(r=ctl.move_joints(FAR)), daemon=True)
    t.start()
    assert arm.first_write.wait(5)
    server = _Server(uvicorn.Config(app), ctl.stop)
    server.handle_exit(signal.SIGTERM, None)
    t.join(1.0)
    assert not t.is_alive()
    assert box["r"].status == "stopped"
    assert server.should_exit is True


class CrashingCamera(FakeCamera):
    def grab(self):
        raise RuntimeError("driver exploded")


def test_camera_driver_crash_is_503_not_500(daemon_factory):
    c = daemon_factory(cameras={"bad": CrashingCamera("bad"), "ok": FakeCamera("ok")})
    r = c.get("/cameras/bad/frame")
    assert r.status_code == 503
    assert r.json() == {"camera": "bad", "error": "RuntimeError: driver exploded"}
    assert c.get("/cameras/ok/frame").status_code == 200


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_orahd_process_signal_shuts_down_cleanly(tmp_path, sig):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "ORAH_DATA_DIR": str(tmp_path / "data"),
           "PYTHONPATH": os.pathsep.join(sys.path)}
    env.pop("ORAH_FAKE_FAIL_CONNECT", None)
    cmd = [sys.executable, "-m", "orah.daemon.main", "--config", str(_write_config(tmp_path)),
           "--port", str(port)]
    proc = subprocess.Popen(cmd, env=env, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 30
        while True:
            assert proc.poll() is None, proc.stderr.read()
            assert time.monotonic() < deadline, "orahd did not come up"
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.1)
        proc.send_signal(sig)
        code = proc.wait(15)
    finally:
        if proc.poll() is None:
            proc.kill()
    err = proc.stderr.read()
    assert code == 0, err
    assert "Traceback" not in err
    assert "orahd: stopped; the arm holds with torque on; disconnected" in err



# ---- review fix round 1 ---------------------------------------------------------------------


def _moving_server(tmp_path):
    arm = SignalArm(initial=DAEMON_HOME)
    arm.connect()
    app = create_app(daemon_config(), arm=arm, cameras={}, runs_dir=tmp_path, tick_s=0.005)
    return arm, app


def _start_move(base, box):
    def agent():
        with httpx.Client(base_url=base, timeout=10) as c:
            box["move"] = c.post("/move/joints", json={"joints": FAR})

    t = threading.Thread(target=agent, daemon=True)
    t.start()
    return t


def _assert_halted(arm, t, box, t0):
    t.join(5)
    assert not t.is_alive()
    assert box["move"].status_code == 200
    assert box["move"].json()["status"] == "stopped"
    assert time.monotonic() - t0 < 1.0  # the full move takes 1.5 s
    assert arm.torque is True


@pytest.mark.parametrize("header", ["20261127-120000-abcdef", "../../etc"])
def test_stop_with_bad_run_header_still_halts(tmp_path, header):
    arm, app = _moving_server(tmp_path)
    with _serve(app) as base:
        box, t0 = {}, time.monotonic()
        t = _start_move(base, box)
        assert arm.first_write.wait(5)
        r = httpx.post(base + "/stop", headers={"X-Orah-Run": header}, timeout=10)
        assert r.status_code == 200 and r.json()["ok"] is True
        _assert_halted(arm, t, box, t0)
    # the stop is still on record, in the session log, with the bad id named
    stops = [e["payload"] for e in _session_events_at(tmp_path) if e["payload"].get("path") == "/stop"]
    assert stops and stops[0]["bad_run_id"] == header


def _session_events_at(runs_dir):
    files = list((runs_dir / "session").glob("*.jsonl"))
    return [e for f in files if not f.name.startswith("state") for e in _events(f)]


def test_stop_when_logging_fails_still_halts(tmp_path, monkeypatch, capsys):
    arm, app = _moving_server(tmp_path)
    with _serve(app) as base:
        box, t0 = {}, time.monotonic()
        t = _start_move(base, box)
        assert arm.first_write.wait(5)

        def boom(*a, **k):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(app.state.runs, "log_event", boom)
        monkeypatch.setattr(app.state.runs, "log_state", boom)
        r = httpx.post(base + "/stop", timeout=10)
        assert r.status_code == 200
        _assert_halted(arm, t, box, t0)  # the move also returns its result despite logging
        assert set(box["move"].json()) == {"status", "reason", "final_joints", "tip_xyz"}
    assert "No space left on device" in capsys.readouterr().err


def test_move_returns_result_when_logging_fails(daemon_client, monkeypatch):
    def boom(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(daemon_client.app.state.runs, "log_event", boom)
    monkeypatch.setattr(daemon_client.app.state.runs, "log_state", boom)
    r = daemon_client.post("/move/joints", json={"joints": NEAR})
    assert r.status_code == 200 and r.json()["status"] == "done"


@pytest.mark.parametrize("path", ["/relax", "/resume"])
def test_control_with_bad_run_header_still_acts(daemon_client, path):
    c = daemon_client
    c.post("/stop")
    r = c.post(path, headers={"X-Orah-Run": "bogus"})
    assert r.status_code == 200
    s = c.get("/state").json()
    if path == "/relax":
        assert s["torque"] is False
    else:
        assert s["stop_latched"] is False


def test_heartbeat_is_not_logged(daemon_client):
    c = daemon_client
    run_id = _start_run(c)
    for _ in range(3):
        assert c.post("/heartbeat", headers={"X-Orah-Run": run_id}).json() == {"ok": True}
    c.post("/heartbeat")
    evs = _events(_run_dir(c, run_id) / "events.jsonl") + _session_events(c)
    assert not any("heartbeat" in json.dumps(e) for e in evs)


def test_stop_is_not_starved_by_a_full_threadpool(tmp_path):
    import anyio.to_thread

    arm, app = _moving_server(tmp_path)

    @app.post("/_test/limit_threads")
    async def _limit():  # one worker thread: the running move takes it
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        return {}

    with _serve(app) as base:
        httpx.post(base + "/_test/limit_threads")
        box, t0 = {}, time.monotonic()
        t = _start_move(base, box)
        assert arm.first_write.wait(5)
        r = httpx.post(base + "/stop", timeout=10)
        assert r.status_code == 200
        _assert_halted(arm, t, box, t0)
        httpx.post(base + "/resume", timeout=10)
        r = httpx.post(base + "/relax", timeout=10)  # relax must also get through
        assert r.status_code == 200 and arm.torque is False


@pytest.mark.parametrize("path", ["/relax", "/home", "/stop", "/move/joints"])
def test_cross_origin_request_is_403_and_does_nothing(daemon_client, path):
    c = daemon_client
    arm = c.app.state.arm
    before = len(arm.history)
    h = {"Origin": "https://evil.example", "Content-Type": "text/plain"}
    r = c.post(path, headers=h, content='{"joints": {"shoulder_pan": 5}}')
    assert r.status_code == 403
    assert "Origin" in r.json()["detail"]
    s = c.get("/state").json()
    assert s["torque"] is True and s["stop_latched"] is False
    assert len(arm.history) == before


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8765", "127.0.0.1.evil.example"])
def test_foreign_host_header_is_403(daemon_client, host):
    r = daemon_client.post("/relax", headers={"Host": host})
    assert r.status_code == 403
    assert "Host" in r.json()["detail"]
    assert daemon_client.app.state.arm.torque is True


@pytest.mark.parametrize("host", ["localhost", "localhost:8765", "127.0.0.1:1", "[::1]:8765"])
def test_loopback_host_headers_allowed(daemon_client, host):
    assert daemon_client.get("/health", headers={"Host": host}).status_code == 200


def test_foreign_host_allowed_when_bound_to_a_non_loopback_address(tmp_path):
    from fastapi.testclient import TestClient

    arm = FakeArm(initial=DAEMON_HOME)
    arm.connect()
    app = create_app(daemon_config(), arm=arm, cameras={}, runs_dir=tmp_path, bind_host="0.0.0.0")
    with TestClient(app, base_url="http://robot.tailnet:8765") as c:
        assert c.get("/health").status_code == 200
        assert c.get("/health", headers={"Origin": "https://evil.example"}).status_code == 403


@pytest.mark.parametrize("grab_s", [0.3, 10.0], ids=["slow", "stuck"])
def test_shutdown_waits_briefly_for_a_grab_before_closing(tmp_path, grab_s):
    class SlowCamera(FakeCamera):
        def __init__(self, name):
            super().__init__(name)
            self.entered = threading.Event()
            self.release = threading.Event()
            self.closed_while_grabbing = False

        def grab(self):
            self.entered.set()
            self.release.wait(grab_s)
            self.release.set()
            return super().grab()

        def close(self):
            if not self.release.is_set():
                self.closed_while_grabbing = True
            super().close()

    arm = FakeArm(initial=DAEMON_HOME)
    arm.connect()
    cam = SlowCamera("wrist")
    app = create_app(daemon_config(), arm=arm, cameras={"wrist": cam}, runs_dir=tmp_path)
    with _serve(app) as base:
        t = threading.Thread(target=lambda: httpx.get(base + "/cameras/wrist/frame", timeout=15))
        t.start()
        assert cam.entered.wait(5)
        t0 = time.monotonic()
        app.state.shutdown()
        took = time.monotonic() - t0
        assert arm.connected is False and arm.torque is True
        if grab_s < 1:
            assert cam.closed_while_grabbing is False  # waited for the grab to finish
        else:
            assert took < 3.0  # a stuck driver cannot hang shutdown
        cam.release.set()
        t.join(10)


def test_health_exposes_heartbeat_timeout(daemon_client):
    assert daemon_client.get("/health").json()["heartbeat_timeout_s"] == 5.0


# ---- latch epoch (R28) ------------------------------------------------------------------------


def test_stop_reports_epoch_and_latcher(daemon_client):
    c = daemon_client
    a = c.post("/stop", headers={"X-Orah-Client": "code-session"}).json()
    b = c.post("/stop", headers={"X-Orah-Client": "cli"}).json()
    assert a["already_latched"] is False and b["already_latched"] is True
    assert b["stop_id"] == a["stop_id"] + 1
    assert c.get("/state").json()["latched_by"] == "cli"


def test_resume_with_stale_stop_id_refused(daemon_client):
    c = daemon_client
    own = c.post("/stop", headers={"X-Orah-Client": "code-session"}).json()["stop_id"]
    c.post("/relax", headers={"X-Orah-Client": "cli"})
    r = c.post("/resume", json={"stop_id": own}).json()
    assert r == {"ok": False, "resumed": False, "latched_by": "cli"}
    s = c.get("/state").json()
    assert s["stop_latched"] is True and s["torque"] is False


def test_resume_with_current_stop_id_clears(daemon_client):
    c = daemon_client
    own = c.post("/stop", headers={"X-Orah-Client": "code-session"}).json()["stop_id"]
    assert c.post("/resume", json={"stop_id": own}).json() == {"ok": True, "resumed": True}
    s = c.get("/state").json()
    assert s["stop_latched"] is False and s["latched_by"] is None


# ---- only the operator resumes (R31) ----------------------------------------------------------


@pytest.mark.parametrize("client", ["code-session", "code", "agent", "mcp"])
def test_agent_clients_cannot_resume_unconditionally(daemon_client, client):
    c = daemon_client
    c.post("/stop", headers={"X-Orah-Client": "cli"})
    r = c.post("/resume", headers={"X-Orah-Client": client})
    assert r.status_code == 403
    assert "only the operator can resume the arm" in r.json()["detail"]
    assert c.get("/state").json()["stop_latched"] is True


@pytest.mark.parametrize("headers", [{}, {"X-Orah-Client": "cli"}])
def test_operator_resume_still_works(daemon_client, headers):
    c = daemon_client
    c.post("/stop", headers={"X-Orah-Client": "cli"})
    assert c.post("/resume", headers=headers).json() == {"ok": True, "resumed": True}
    assert c.get("/state").json()["stop_latched"] is False


def test_agent_client_may_resume_its_own_stop(daemon_client):
    c = daemon_client
    h = {"X-Orah-Client": "code-session"}
    own = c.post("/stop", headers=h).json()["stop_id"]
    assert c.post("/resume", headers=h, json={"stop_id": own}).json()["resumed"] is True


def test_stop_reports_latched_by(daemon_client):
    c = daemon_client
    c.post("/stop", headers={"X-Orah-Client": "cli"})
    r = c.post("/stop", headers={"X-Orah-Client": "code-session"}).json()
    assert r["already_latched"] is True and r["latched_by"] == "cli"


def test_latch_reasons_do_not_invite_post_resume(daemon_client):
    c = daemon_client
    c.post("/stop")
    assert "POST /resume" not in c.get("/state").json()["stop_reason"]


def test_agent_stop_over_operator_latch_cannot_resume_it(daemon_client):
    c = daemon_client
    c.post("/stop", headers={"X-Orah-Client": "cli"})
    h = {"X-Orah-Client": "code"}
    piggy = c.post("/stop", headers=h).json()["stop_id"]
    r = c.post("/resume", headers=h, json={"stop_id": piggy}).json()
    assert r["resumed"] is False
    assert c.get("/state").json()["stop_latched"] is True
