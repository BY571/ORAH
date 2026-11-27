import asyncio
import base64
import json

import numpy as np
import pytest
from conftest import daemon_config
from mcp import Client

from orah.library import Library
from orah.mcp_server import build_server
from orah.sdk import Cameras, Robot
from orah.tools import ToolContext, build_tools


class FakeSession:
    def __init__(self):
        self.run_id = None
        self.restarts = 0
        self.timeout_s = 60.0

    def restart(self):
        self.restarts += 1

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
    assert images[0].mime_type == "image/png"
    assert base64.b64decode(images[0].data)[:4] == b"\x89PNG"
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


def test_daemon_down_gives_clear_text(tmp_path):
    server = build_server(make_ctx("http://127.0.0.1:9", tmp_path))
    for name, args in [("robot_state", {}), ("observe", {}), ("start_run", {"task": "x"})]:
        assert "orahd is not running: start it with `orahd`" in text_of(call(server, name, args))


def test_unknown_argument_not_injected(ctx):
    res = call(build_server(ctx), "robot_state", {"bogus": 1})
    assert "unknown argument" in text_of(res)


def test_image_helper_png_roundtrip():
    from orah.mcp_server import to_content
    from orah.tools import ToolResult

    out = to_content(ToolResult("hi", [("a", np.zeros((4, 4, 3), np.uint8))]))
    assert [c.type for c in out] == ["text", "image"]
