import json
import os
import time

import httpx
import numpy as np
import pytest

from orah.library import Library
from orah.session import CodeSession, ExecResult


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    monkeypatch.setenv("ORAH_DATA_DIR", str(d))
    return d


@pytest.fixture
def make_session(live_daemon, data_dir):
    """Start CodeSessions against the live daemon; every kernel is shut down afterwards."""
    url, _ = live_daemon
    sessions = []

    def make(run_id=None, timeout_s=60.0, **kw):
        s = CodeSession(url, run_id, timeout_s=timeout_s, **kw)
        sessions.append(s)
        s.start()
        return s

    try:
        yield make
    finally:
        for s in sessions:
            s.shutdown()


@pytest.fixture
def session(make_session):
    return make_session()


def _events(app, run_id=None):
    runs = app.state.runs.runs_dir
    files = [runs / run_id / "events.jsonl"] if run_id else sorted((runs / "session").glob("*.jsonl"))
    out = []
    for f in files:
        out += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    return out


def test_state_persists_between_runs(session):
    assert session.run("x = 41").error is None
    r = session.run("print(x + 1)")
    assert isinstance(r, ExecResult)
    assert r.stdout.strip() == "42"
    assert r.error is None and not r.timed_out and r.images == []


def test_error_returned_not_raised(session):
    r = session.run("1 / 0")
    assert r.error is not None and "ZeroDivisionError" in r.error
    assert "\x1b[" not in r.error  # ANSI colours stripped for the model
    assert session.run("print('ok')").stdout.strip() == "ok"


def test_last_expression_value_is_returned(session):
    assert session.run("6 * 7").stdout.strip() == "42"


def test_show_returns_image(session):
    r = session.run(
        "img = np.zeros((20, 30, 3), np.uint8); img[..., 0] = 255; img[0, 0] = (1, 2, 3)\n"
        "show(img)"
    )
    assert r.error is None
    assert len(r.images) == 1
    img = r.images[0]
    assert img.shape == (20, 30, 3) and img.dtype == np.uint8
    assert tuple(img[0, 0]) == (1, 2, 3)  # RGB order survives the round trip
    assert tuple(img[5, 5]) == (255, 0, 0)


def test_show_rejects_non_rgb_uint8(session):
    r = session.run("show(np.zeros((4, 4), np.float32))")
    assert r.error is not None and "uint8" in r.error
    assert r.images == []


def test_show_camera_frame(session):
    r = session.run("show(cams.grab('wrist'))")
    assert r.error is None
    assert r.images[0].shape == (480, 640, 3)


def test_robot_preloaded(session):
    r = session.run("print(robot.joints())")
    assert r.error is None
    assert "shoulder_pan" in r.stdout


def test_infinite_loop_times_out_and_session_survives(session):
    session.run("y = 5")
    t0 = time.monotonic()
    r = session.run("while True: pass", timeout_s=1.0)
    assert r.timed_out
    assert r.error is not None and "timed out" in r.error
    assert time.monotonic() - t0 < 4.0
    assert session.run("print(1)").stdout.strip() == "1"
    assert session.run("print(y)").stdout.strip() == "5"  # interrupted, not restarted


def test_unresponsive_kernel_is_restarted(session):
    # SIGINT is ignored, so the interrupt cannot end the cell: the kernel must be restarted.
    r = session.run(
        "import signal, time\nsignal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "while True: time.sleep(0.05)",
        timeout_s=0.5,
    )
    assert r.timed_out and "restarted" in r.error
    r = session.run("print(robot.joints()['gripper'])")  # preloads are back
    assert r.error is None


def test_timeout_stops_motion(live_daemon, session):
    _, app = live_daemon
    r = session.run(
        "res = robot.move_joints(shoulder_pan=90.0, speed=0.1)", timeout_s=0.5
    )
    assert r.timed_out
    ctl = app.state.ctl
    assert ctl.moving is False
    assert ctl.stop_latched  # the timeout stop latches like any stop (R17)
    pan = app.state.arm.read_joints()["shoulder_pan"]
    assert pan < 20.0, pan  # stopped early, nowhere near the 90 deg goal
    time.sleep(0.3)
    assert app.state.arm.read_joints()["shoulder_pan"] == pytest.approx(pan, abs=0.5)  # holds
    # the session resumes its own timeout stop before the next cell
    r = session.run("print(robot.move_joints(shoulder_pan=pan_now + 1.0).status)".replace(
        "pan_now", repr(pan)))
    assert r.error is None and r.stdout.strip() == "done"
    assert not ctl.stop_latched


def test_operator_stop_is_not_auto_resumed(live_daemon, session):
    url, app = live_daemon
    httpx.post(f"{url}/stop")
    r = session.run("print(robot.move_joints(shoulder_pan=5.0).status)")
    assert r.stdout.splitlines()[0] == "stopped"  # the latch refuses the move
    assert app.state.ctl.stop_latched


def test_kernel_death_is_reported_and_session_recovers(session):
    r = session.run("import os; os._exit(1)", timeout_s=10)
    assert r.error is not None and "died" in r.error
    assert session.run("print(2)").stdout.strip() == "2"


def test_restart_clears_state(session):
    session.run("z = 1")
    session.restart()
    assert "NameError" in session.run("z").error
    assert session.run("print(type(robot).__name__)").stdout.strip() == "Robot"


def test_run_id_reaches_kernel_and_sdk(live_daemon, make_session):
    url, app = live_daemon
    run_id = httpx.post(f"{url}/runs", json={"task": "t", "agent": "a", "client": "c"}).json()[
        "run_id"
    ]
    s = make_session(run_id=run_id)
    r = s.run("import os; print(os.environ['ORAH_RUN_ID'], robot.run_id, cams.run_id)")
    assert r.stdout.split() == [run_id] * 3
    s.run("robot.joints()")
    requests = [e for e in _events(app, run_id) if e["kind"] == "request"]
    assert any(e["payload"]["path"] == "/state" for e in requests)


def test_no_run_id_means_no_env(make_session, monkeypatch):
    monkeypatch.setenv("ORAH_RUN_ID", "20000101-000000-abcdef")
    s = make_session(run_id=None)
    r = s.run("import os; print(os.environ.get('ORAH_RUN_ID'), robot.run_id)")
    assert r.stdout.split() == ["None", "None"]


def test_cells_logged_as_code_events(live_daemon, make_session):
    url, app = live_daemon
    run_id = httpx.post(f"{url}/runs", json={"task": "t", "agent": "a", "client": "c"}).json()[
        "run_id"
    ]
    s = make_session(run_id=run_id)
    s.run("a = 1")
    s.run("1 / 0")
    s.run("while True: pass", timeout_s=0.5)
    code = [e["payload"] for e in _events(app, run_id) if e["kind"] == "client.code"]
    assert [c["seq"] for c in code] == [1, 2, 3]
    assert code[0] == {"seq": 1, "code": "a = 1", "timed_out": False, "error": None}
    assert "ZeroDivisionError" in code[1]["error"]
    assert code[2]["timed_out"] is True
    startup_leak = [c for c in code if "import numpy" in c["code"]]
    assert startup_leak == []  # only agent cells are logged


def test_code_events_without_run_go_to_session_log(live_daemon, session):
    _, app = live_daemon
    session.run("b = 2")
    code = [e["payload"] for e in _events(app) if e["kind"] == "client.code"]
    assert code == [{"seq": 1, "code": "b = 2", "timed_out": False, "error": None}]


def test_saved_skills_importable_and_reloaded(data_dir, session):
    lib = Library(data_dir / "library")
    lib.save_skill("twice", "def twice(x):\n    return 2 * x\n", "double", [], None)
    r = session.run("from orah_lib import twice\nprint(twice(4))")
    assert r.error is None, r.error
    assert r.stdout.strip() == "8"
    lib.save_skill("twice", "def twice(x):\n    return 3 * x\n", "triple now", [], None)
    r = session.run("from orah_lib import twice\nprint(twice(4))")
    assert r.stdout.strip() == "12"
    lib.save_skill("half", "def half(x):\n    return x / 2\n", "half", [], None)
    r = session.run("from orah_lib import half\nprint(half(4))")
    assert r.error is None, r.error
    assert r.stdout.strip() == "2.0"


def test_saved_skills_see_the_preloads(data_dir, session):
    # a skill written in the session uses robot, cams, np, ... without importing them
    lib = Library(data_dir / "library")
    lib.save_skill("probe", "def probe():\n    return [type(o).__name__ for o in "
                   "(robot, cams, np.zeros(1), cv2, show)]\n", "probe", [], None)
    r = session.run("from orah_lib import probe\nprint(probe())")
    assert r.error is None, r.error
    assert r.stdout.strip() == "['Robot', 'Cameras', 'ndarray', 'module', 'function']"
    r = session.run("import orah_lib.probe as m\nprint('robot' in vars(m))")
    assert r.stdout.strip() == "False"  # found through builtins, not copied into the module


def test_shutdown_leaves_no_kernel_process(live_daemon, data_dir):
    url, _ = live_daemon
    s = CodeSession(url, None)
    s.start()
    try:
        pid = int(s.run("import os; print(os.getpid())").stdout)
    finally:
        s.shutdown()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.05)
    pytest.fail(f"kernel process {pid} still alive after shutdown")


# ---- review fixes: latch epoch (R28) ---------------------------------------------------------


def test_operator_stop_after_timeout_is_not_cleared(live_daemon, session):
    url, app = live_daemon
    assert session.run("while True: pass", timeout_s=0.5).timed_out
    httpx.post(f"{url}/stop", headers={"X-Orah-Client": "cli"})
    r = session.run("print(robot.move_joints(shoulder_pan=5.0).status)")
    assert r.stdout.splitlines()[0] == "stopped"
    assert "the operator stopped the arm; the operator must resume the arm" in r.error
    assert app.state.ctl.stop_latched


def test_operator_relax_after_timeout_keeps_torque_off(live_daemon, session):
    url, app = live_daemon
    assert session.run("while True: pass", timeout_s=0.5).timed_out
    httpx.post(f"{url}/relax", headers={"X-Orah-Client": "cli"})
    r = session.run("print(robot.move_joints(shoulder_pan=5.0).status)")
    assert r.stdout.splitlines()[0] == "stopped"
    assert app.state.ctl.state()["torque"] is False
    assert app.state.arm.read_joints()["shoulder_pan"] == pytest.approx(0.0, abs=0.01)


def test_timeout_while_operator_latched_does_not_resume(live_daemon, session):
    url, app = live_daemon
    httpx.post(f"{url}/stop", headers={"X-Orah-Client": "cli"})
    assert session.run("while True: pass", timeout_s=0.5).timed_out
    r = session.run("print(robot.move_joints(shoulder_pan=5.0).status)")
    assert r.stdout.splitlines()[0] == "stopped"
    assert app.state.ctl.stop_latched


# ---- review fixes: output caps (R29) -----------------------------------------------------------


def test_stdout_is_capped_keeping_head_and_tail(session):
    r = session.run("print('H' + 'x' * 200_000 + 'T')")
    assert len(r.stdout) < 51_000
    assert r.stdout.startswith("H") and r.stdout.rstrip().endswith("T")
    assert "chars truncated]" in r.stdout


def test_error_is_capped_keeping_head_and_tail(session):
    r = session.run("raise ValueError('H' + 'x' * 100_000 + 'T')")
    assert len(r.error) < 21_000
    assert "Traceback" in r.error[:2000] or "ValueError" in r.error[:2000]
    assert r.error.rstrip().endswith("T")
    assert "chars truncated]" in r.error


def test_at_most_eight_images_per_cell(session):
    r = session.run("for i in range(11): show(np.full((4, 4, 3), i, np.uint8))")
    assert len(r.images) == 8
    assert int(r.images[-1][0, 0, 0]) == 7
    assert "3 images dropped" in r.stdout


def test_oversized_png_is_dropped_before_decoding(session):
    r = session.run(
        "show(np.random.default_rng(0).integers(0, 256, (1800, 1800, 3), dtype=np.uint8))"
    )
    assert r.images == []
    assert "larger than 5 MB" in r.stdout


# ---- review fixes: workdir and env (R30) -------------------------------------------------------


def test_kernel_cwd_is_the_scratch_workdir(live_daemon, make_session, data_dir):
    url, _ = live_daemon
    run_id = httpx.post(f"{url}/runs", json={"task": "t", "agent": "a", "client": "c"}).json()[
        "run_id"
    ]
    s = make_session(run_id=run_id)
    assert s.workdir == data_dir / "scratch" / run_id and s.workdir.is_dir()
    assert s.run("import os; print(os.getcwd())").stdout.strip() == str(s.workdir)
    anon = make_session()
    assert anon.workdir.parent == data_dir / "scratch"
    assert anon.workdir.name.startswith("session-") and anon.workdir.is_dir()


def test_secrets_are_dropped_from_kernel_env(make_session, monkeypatch, tmp_path):
    import yaml
    from conftest import daemon_config

    cfg = daemon_config().model_dump(mode="json")
    cfg["agents"]["a"]["key_env"] = "WEIRDNAME"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ORAH_CONFIG", str(path))
    names = ["WEIRDNAME", "FOO_API_KEY", "GH_TOKEN", "MY_SECRET", "DB_PASSWORD", "CUSTOM",
             "AWS_ACCESS_KEY", "GCP_CREDENTIALS", "HARMLESS"]
    for n in names:
        monkeypatch.setenv(n, "x")
    s = make_session(drop_env={"CUSTOM"})
    r = s.run(f"import os; print([n for n in {names!r} if n in os.environ])")
    assert r.stdout.strip() == "['HARMLESS']"


# ---- review fixes: minors ----------------------------------------------------------------------


def test_library_refresh_failure_is_reported(data_dir, session):
    session.run("import importlib; importlib.invalidate_caches = None")
    Library(data_dir / "library").save_skill("one", "def one():\n    return 1\n", "1", [], None)
    r = session.run("print('after')")
    assert r.stdout.strip() == "after"
    assert r.error is not None and "skill library refresh failed" in r.error


def test_timeout_reports_the_interrupted_line(session):
    r = session.run("n = 0\nwhile True:\n    n += 1", timeout_s=0.5)
    assert r.timed_out and "n += 1" in r.error


# ---- round 2: only the operator resumes (R31) --------------------------------------------------


def test_agent_code_cannot_clear_operator_stop(live_daemon, session):
    url, app = live_daemon
    httpx.post(f"{url}/stop", headers={"X-Orah-Client": "cli"})
    r = session.run("robot.resume()")
    assert r.error is not None and "only the operator can resume" in r.error
    assert app.state.ctl.stop_latched
    r = session.run("print(robot.move_joints(shoulder_pan=5.0).reason)")
    assert "POST /resume" not in r.stdout and "orah resume" not in r.stdout
    assert "the operator must resume the arm" in r.stdout


def test_kernel_sdk_defaults_to_the_code_client(live_daemon, session):
    # honest agent code that builds its own Robot() must not count as an operator
    url, app = live_daemon
    httpx.post(f"{url}/stop", headers={"X-Orah-Client": "cli"})
    r = session.run("import os; from orah import Robot; print(os.environ['ORAH_CLIENT'])\n"
                    "Robot().resume()")
    assert r.stdout.strip() == "code"
    assert r.error is not None and "only the operator can resume" in r.error
    r = session.run("Robot().start_run('sneak')")
    assert r.error is not None and "409" in r.error and "operator must resume" in r.error
    assert app.state.ctl.stop_latched


def test_kernel_death_names_the_existing_latch(live_daemon, session):
    url, _ = live_daemon
    httpx.post(f"{url}/stop", headers={"X-Orah-Client": "cli"})
    r = session.run("import os; os._exit(1)", timeout_s=10)
    assert "already stopped by cli" in r.error


def test_kernel_stop_over_operator_latch_cannot_resume_it(live_daemon, session):
    url, app = live_daemon
    httpx.post(f"{url}/stop", headers={"X-Orah-Client": "cli"})
    r = session.run(
        "r = robot._json('POST', '/stop')\n"
        "print(robot._json('POST', '/resume', json={'stop_id': r['stop_id']})['resumed'])"
    )
    assert r.stdout.strip() == "False"
    assert app.state.ctl.stop_latched


def test_interrupt_from_another_thread_ends_the_cell_now(session):
    import threading

    box = {}
    t = threading.Thread(target=lambda: box.update(r=session.run("import time; time.sleep(30)")))
    t0 = time.monotonic()
    t.start()
    time.sleep(1.0)
    session.interrupt()
    t.join(10)
    assert not t.is_alive() and time.monotonic() - t0 < 8
    assert "KeyboardInterrupt" in (box["r"].error or "")
    assert session.run("print(1 + 1)").stdout.strip() == "2"


def test_concurrent_runs_are_serialised(session):
    import threading

    code = "import time; t0 = time.monotonic(); time.sleep(0.5); print(t0, time.monotonic())"
    out = {}

    def go(i):
        out[i] = session.run(code)

    ts = [threading.Thread(target=go, args=(i,)) for i in (1, 2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    spans = sorted(tuple(float(x) for x in r.stdout.split()) for r in out.values())
    assert len(spans) == 2 and spans[0][1] <= spans[1][0]  # executions do not overlap


def test_set_run_id_restarts_kernel_in_run_workdir(session, data_dir):
    session.run("x = 1")
    session.set_run_id("run42")
    assert session.run_id == "run42"
    assert session.workdir == data_dir / "scratch" / "run42"
    r = session.run("import os; print(os.environ['ORAH_RUN_ID'], os.getcwd(), robot.run_id)")
    assert r.stdout.split()[0] == "run42" and r.stdout.split()[2] == "run42"
    assert r.stdout.split()[1].endswith("run42")
    assert "NameError" in (session.run("x").error or "")
    session.set_run_id(None)
    assert "ORAH_RUN_ID" not in session.run("import os; print(dict(os.environ))").stdout


def test_set_run_id_rejects_bad_id(session):
    with pytest.raises(ValueError):
        session.set_run_id("../x")


def test_kernel_stdout_goes_to_stderr_not_parent_stdout(live_daemon, data_dir):
    import subprocess
    import sys

    url, _ = live_daemon
    code = (
        "from orah.session import CodeSession\n"
        f"s = CodeSession({url!r}, None)\n"
        "s.start()\n"
        "s.run(\"import os; os.system('echo LEAK_Y')\")\n"
        "s.shutdown()\n"
    )
    env = {**os.environ, "ORAH_DATA_DIR": str(data_dir)}
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                       timeout=60, check=False)
    assert "LEAK_Y" not in p.stdout
    assert "LEAK_Y" in p.stderr


def test_a_cell_says_when_its_moves_were_not_done(session):
    # the code ignores the result; the cell output still says the move was rejected and why
    r = session.run("robot.move_joints(shoulder_pan=5000.0)\nrobot.move_joints(shoulder_pan=1.0)\nprint('end')")
    assert r.error is None, r.error
    assert "end" in r.stdout
    assert "[robot: 1 of 2 moves in this cell were not done: rejected x1 (" in r.stdout
    assert "outside limits" in r.stdout
    r = session.run("print(robot.move_joints(shoulder_pan=2.0).status)")
    assert r.stdout.strip() == "done"  # counted per cell: nothing carried over
