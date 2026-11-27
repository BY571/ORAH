import asyncio
import base64
import json

import numpy as np
import pytest
from conftest import daemon_config
from mcp import Client

from orah.library import Library
from orah.mcp_server import build_server, to_content
from orah.sdk import Cameras, Robot
from orah.tools import ToolContext, ToolResult, build_tools


class FakeSession:
    def __init__(self):
        self.run_id = None
        self.restarts = 0
        self.fail = False
        self.shut = False
        self.timeout_s = 60.0

    def restart(self):
        self.restarts += 1

    def set_run_id(self, run_id):
        if self.fail:
            raise RuntimeError("kernel gone")
        self.run_id = run_id
        self.restarts += 1

    def shutdown(self):
        self.shut = True

    def run(self, code, timeout_s=None):
        raise AssertionError("not used")


def make_ctx(url, tmp_path):
    return ToolContext(
        Robot(url, client="mcp"), Cameras(url, client="mcp"), FakeSession(),
        Library(tmp_path / "lib"), daemon_config(), None,
    )


def call(server, name, args=None):
    async def go():
        async with Client(server) as c:
            return await c.call_tool(name, args or {})

    return asyncio.run(go())


def text_of(res):
    return "\n".join(c.text for c in res.content if c.type == "text")


@pytest.fixture
def data_dir_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))


@pytest.fixture
def ctx(live_daemon, tmp_path):
    url, _ = live_daemon
    return make_ctx(url, tmp_path)


def test_mcp_lists_same_tools_plus_run_tools(ctx):
    server = build_server(ctx)

    async def go():
        async with Client(server) as c:
            return (await c.list_tools()).tools

    tools = asyncio.run(go())
    expected = {t.name: t for t in build_tools(ctx)}
    names = [t.name for t in tools]
    assert names == [*expected, "start_run", "end_run"]
    for t in tools[: len(expected)]:
        assert t.input_schema == expected[t.name].schema
        assert t.description == expected[t.name].description


def test_mcp_observe_returns_image_content(ctx):
    res = call(build_server(ctx), "observe")
    assert not res.is_error
    images = [c for c in res.content if c.type == "image"]
    assert len(images) == 1  # live_daemon has one camera
    assert images[0].mime_type == "image/jpeg"
    assert base64.b64decode(images[0].data)[:3] == b"\xff\xd8\xff"
    assert "1 image(s)" in text_of(res)


def test_mcp_start_run_sets_header_on_daemon_requests(ctx, live_daemon):
    _, app = live_daemon
    server = build_server(ctx)
    run_id = text_of(call(server, "start_run", {"task": "stack cubes"})).strip()
    assert run_id
    assert ctx.robot.run_id == ctx.cams.run_id == ctx.session.run_id == run_id
    assert ctx.run_id == run_id
    assert ctx.session.restarts == 1  # kernel restarted so code logs to the run
    assert app.state.runs.active_run() == run_id
    call(server, "robot_state")
    call(server, "observe")
    events = (app.state.runs._dir(run_id) / "events.jsonl").read_text()
    kinds = [json.loads(line)["kind"] for line in events.splitlines()]
    assert kinds.count("request") >= 3  # start + the two calls carry X-Orah-Run
    assert '"mcp"' in events  # client name


def test_start_run_twice_names_open_run(ctx):
    server = build_server(ctx)
    run_id = text_of(call(server, "start_run", {"task": "a"})).strip()
    res = call(server, "start_run", {"task": "b"})
    assert "error" in text_of(res)
    assert run_id in text_of(res)
    assert ctx.robot.run_id == run_id


def test_end_run_writes_verdict_and_clears_run(ctx, live_daemon):
    _, app = live_daemon
    server = build_server(ctx)
    run_id = text_of(call(server, "start_run", {"task": "a"})).strip()
    run_dir = app.state.runs._dir(run_id)
    res = call(server, "end_run", {"solved": True, "note": "cube is stacked"})
    assert not res.is_error and "error" not in text_of(res)
    verdict = json.loads((run_dir / "verdict.json").read_text())
    assert verdict["solved"] is True and verdict["note"] == "cube is stacked"
    assert ctx.robot.run_id is None and ctx.cams.run_id is None
    assert ctx.session.run_id is None and ctx.run_id is None
    assert app.state.runs.active_run() is None
    assert "no open run" in text_of(call(server, "end_run", {"solved": None, "note": ""}))


def test_end_run_of_a_run_already_ended_elsewhere(ctx, live_daemon):
    _, app = live_daemon
    server = build_server(ctx)
    run_id = text_of(call(server, "start_run", {"task": "a"})).strip()
    app.state.runs.end_run(run_id, {"solved": None, "note": "orahd shut down"})
    res = call(server, "end_run", {"solved": True, "note": "late"})
    assert not res.is_error and "already ended" in text_of(res)
    assert ctx.run_id is None


def test_daemon_down_gives_clear_text(tmp_path):
    server = build_server(make_ctx("http://127.0.0.1:9", tmp_path))
    for name, args in [("robot_state", {}), ("observe", {}), ("start_run", {"task": "x"})]:
        assert "orahd is not running: start it with `orahd`" in text_of(call(server, name, args))


def test_unknown_argument_not_injected(ctx):
    res = call(build_server(ctx), "robot_state", {"bogus": 1})
    assert "unknown argument" in text_of(res)


def test_image_helper_encodes_small_image():
    from orah.mcp_server import to_content
    from orah.tools import ToolResult

    out = to_content(ToolResult("hi", [("a", np.zeros((4, 4, 3), np.uint8))]))
    assert [c.type for c in out] == ["text", "image"]


def test_big_image_is_capped_and_jpeg():
    import cv2

    out = to_content(ToolResult("", [("a", np.zeros((1500, 3000, 3), np.uint8))]))
    img = cv2.imdecode(np.frombuffer(base64.b64decode(out[1].data), np.uint8), cv2.IMREAD_COLOR)
    assert out[1].mime_type == "image/jpeg"
    assert max(img.shape[:2]) == 1024


def test_errors_set_is_error(tmp_path, ctx):
    assert call(build_server(ctx), "robot_state", {"bogus": 1}).is_error
    down = build_server(make_ctx("http://127.0.0.1:9", tmp_path))
    assert call(down, "robot_state").is_error
    assert not call(build_server(ctx), "robot_state").is_error


def test_start_run_refused_while_stop_latched(ctx, live_daemon):
    _, app = live_daemon
    ctx.robot.stop()
    res = call(build_server(ctx), "start_run", {"task": "x"})
    assert res.is_error
    assert "the arm is stopped" in text_of(res) and "operator must resume the arm" in text_of(res) and "orah resume" not in text_of(res)
    assert ctx.run_id is None and app.state.runs.active_run() is None
    assert app.state.ctl.stop_latched


def test_end_run_clears_state_even_if_restart_fails(ctx):
    server = build_server(ctx)
    call(server, "start_run", {"task": "a"})
    ctx.session.fail = True
    res = call(server, "end_run", {"solved": False, "note": "n"})
    assert "could not restart" in text_of(res)
    assert ctx.run_id is None and ctx.robot.run_id is None and ctx.cams.run_id is None


def test_finish_run_stops_arm_and_ends_run(ctx, live_daemon):
    _, app = live_daemon
    server = build_server(ctx)
    run_id = text_of(call(server, "start_run", {"task": "a"})).strip()
    run_dir = app.state.runs._dir(run_id)
    from orah.mcp_server import finish_run

    finish_run(ctx)
    verdict = json.loads((run_dir / "verdict.json").read_text())
    assert verdict == {"solved": None, "note": "mcp client disconnected", "judge": "mcp-client"}
    assert app.state.ctl.stop_latched
    assert ctx.run_id is None
    from orah.mcp_server import finish_run

    finish_run(ctx)  # no open run: no-op


# ---- real `orah mcp` subprocess over stdio -------------------------------------------------


@pytest.fixture
def mcp_env(live_daemon, tmp_path):
    import os

    import yaml

    url, app = live_daemon
    cfg = daemon_config().model_dump(mode="json")
    cfg["daemon"]["port"] = int(url.rsplit(":", 1)[1])
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "ORAH_CONFIG": str(path), "ORAH_DATA_DIR": str(tmp_path / "data")}
    src = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return env, app


def _spawn(env):
    import subprocess
    import sys

    return subprocess.Popen(
        [sys.executable, "-c", "from orah.cli import app; app()", "mcp"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env=env, text=True,
    )


def _rpc(proc, id_, method, params):
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": id_, "method": method,
                                 "params": params}) + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        assert line, "server closed stdout"
        msg = json.loads(line)  # every stdout line must be JSON-RPC
        assert msg["jsonrpc"] == "2.0"
        if msg.get("id") == id_:
            return msg


def _init(proc):
    _rpc(proc, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "t", "version": "1"}})
    proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
    proc.stdin.flush()


def test_kernel_output_never_reaches_mcp_stdout(mcp_env):
    env, _ = mcp_env
    proc = _spawn(env)
    try:
        _init(proc)
        res = _rpc(proc, 2, "tools/call", {"name": "run_python", "arguments": {
            "code": "import os; os.system('echo LEAK_X'); print('ok')"}})
        assert "ok" in json.dumps(res)
        proc.stdin.close()
        rest = proc.stdout.read()
        for line in rest.splitlines():
            json.loads(line)
        assert "LEAK_X" not in rest
        proc.wait(20)
    finally:
        proc.kill()


def _wait_verdict(app, timeout=15):
    import time

    t0 = time.time()
    while time.time() - t0 < timeout:
        for d in app.state.runs.runs_dir.glob("*/verdict.json") if hasattr(
                app.state.runs, "runs_dir") else []:
            return json.loads(d.read_text())
        time.sleep(0.1)
    return None


@pytest.mark.parametrize("how", ["eof", "sigterm"])
def test_disconnect_ends_open_run(mcp_env, how):
    import signal

    env, app = mcp_env
    proc = _spawn(env)
    try:
        _init(proc)
        _rpc(proc, 2, "tools/call", {"name": "start_run", "arguments": {"task": "t"}})
        if how == "eof":
            proc.stdin.close()
        else:
            proc.send_signal(signal.SIGTERM)
        proc.wait(30)
    finally:
        proc.kill()
    verdict = _wait_verdict(app)
    assert verdict and verdict["note"] == "mcp client disconnected"
    assert app.state.ctl.stop_latched


def test_exit_cleanup_is_bounded_with_hung_daemon_and_busy_cell(live_daemon, tmp_path, data_dir_env):
    import os
    import socket
    import threading
    import time

    from orah.mcp_server import finish_run
    from orah.session import CodeSession

    url, _ = live_daemon
    hole = socket.socket()
    hole.bind(("127.0.0.1", 0))
    hole.listen(8)  # accepts connections, never answers
    hole_url = f"http://127.0.0.1:{hole.getsockname()[1]}"
    session = CodeSession(url, None)
    session.start()
    try:
        pid = int(session.run("import os; print(os.getpid())").stdout.strip())
        ctx = ToolContext(Robot(hole_url, client="mcp"), Cameras(hole_url, client="mcp"),
                          session, Library(tmp_path / "lib"), daemon_config(), None)
        ctx.robot.run_id = ctx.cams.run_id = ctx.run_id = "r1"
        busy = threading.Thread(target=lambda: session.run("import time; time.sleep(120)"))
        busy.start()
        time.sleep(1.5)
        t0 = time.monotonic()
        finish_run(ctx)
        took = time.monotonic() - t0
        busy.join(15)
        assert took < 25, took
        assert not busy.is_alive()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert ctx.run_id is None and ctx.robot.run_id is None
    finally:
        session.shutdown()
        hole.close()
