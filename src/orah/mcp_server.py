"""MCP adapter: `orah mcp` lets Claude Code, Codex or any MCP client use ORAH's tools.

Serves the exact tools of `build_tools` (names, descriptions and JSON schemas verbatim) plus
`start_run` / `end_run`, since MCP has no session boundary of its own. Tool calls made before
`start_run` go to the daemon's session log. Over stdio nothing but MCP protocol may reach
stdout; diagnostics go to stderr.

Built on the low-level `mcp.server.Server`: mcp 2.x has no `FastMCP`, and `MCPServer` would
regenerate schemas from Python signatures instead of taking the registry's verbatim.
"""

from __future__ import annotations

import base64
import sys

import anyio
import cv2
import numpy as np
from mcp import types
from mcp.server import Server, ServerRequestContext

from orah.secrets import redact
from orah.tools import Tool, ToolContext, ToolResult, build_tools

__all__ = ["build_server", "run_stdio", "to_content"]

DOWN = "orahd is not running: start it with `orahd`"

START_RUN = Tool(
    "start_run",
    "Begin a logged run for a task. Returns the run_id. Call once before working on a task; "
    "everything after it (moves, frames, code, notes) is recorded under that run. Call end_run "
    "when done.",
    {"type": "object",
     "properties": {"task": {"type": "string", "description": "What you are about to do."}},
     "required": ["task"]},
    lambda args: ToolResult(""),  # replaced per server, see build_server
)
END_RUN = Tool(
    "end_run",
    "End the open run and record your verdict: solved (true, false, or null if unsure) and a "
    "short note on what happened.",
    {"type": "object",
     "properties": {"solved": {"type": ["boolean", "null"]},
                    "note": {"type": "string", "description": "One or two sentences."}},
     "required": ["solved", "note"]},
    lambda args: ToolResult(""),
)


MAX_SIDE = 1024
JPEG_QUALITY = 85


def to_content(res: ToolResult) -> list[types.TextContent | types.ImageContent]:
    out: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text=redact(res.text))]
    for _label, rgb in res.images:
        arr = np.ascontiguousarray(rgb)
        scale = MAX_SIDE / max(arr.shape[:2])
        if scale < 1:
            size = (round(arr.shape[1] * scale), round(arr.shape[0] * scale))
            arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            out.append(types.TextContent(type="text", text="error: could not encode an image"))
            continue
        data = base64.b64encode(buf.tobytes()).decode("ascii")
        out.append(types.ImageContent(type="image", data=data, mime_type="image/jpeg"))
    return out


def _clear_run(ctx: ToolContext) -> None:
    """Forget the run everywhere; the code kernel restart is last and may fail on its own."""
    ctx.robot.run_id = None
    ctx.cams.run_id = None
    ctx.run_id = None
    ctx.session.set_run_id(None)


def finish_run(ctx: ToolContext) -> None:
    """Exit cleanup, bounded (about 25 s worst case): kill the kernel first so no cell keeps
    running or moving the arm, then, if a run is open, stop the arm and end the run (10 s
    timeout each), all best effort. Never restarts a kernel."""
    try:
        ctx.session.shutdown()  # lock-free, interrupts any cell in progress
    except Exception as exc:  # noqa: BLE001
        log(f"orah mcp: kernel shutdown failed: {exc}")
    if not ctx.run_id:
        return
    for what, fn in (
        ("stop", ctx.robot.stop),
        ("end run", lambda: ctx.robot.end_run(
            {"solved": None, "note": "mcp client disconnected", "judge": "mcp-client"})),
    ):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - daemon may be gone or hung; keep going
            log(f"orah mcp: could not {what} on exit: {exc}")
    ctx.robot.run_id = None
    ctx.cams.run_id = None
    ctx.run_id = None


def build_server(ctx: ToolContext) -> Server:
    def start_run(args: dict) -> ToolResult:
        extra = sorted(set(args) - {"task"})
        task = args.get("task")
        if extra or not isinstance(task, str) or not task.strip():
            return ToolResult("error: start_run takes one argument: task (non-empty string)")
        if ctx.run_id:
            return ToolResult(
                f"error: run {ctx.run_id} is still open; call end_run first, then start_run")
        try:
            st = ctx.robot.state()
            if st.get("stop_latched"):  # R35: /runs would auto-resume; only the operator may
                return ToolResult(
                    f"error: the arm is stopped (by {st.get('latched_by') or 'unknown'}); "
                    "the operator must resume the arm, then start a run")
            run_id = ctx.robot.start_run(task, agent="mcp")
            ctx.cams.run_id = run_id
            ctx.run_id = run_id
            ctx.session.set_run_id(run_id)
        except Exception as exc:  # noqa: BLE001 - tool handlers never raise
            return ToolResult(f"error: {exc}")
        return ToolResult(run_id)

    def end_run(args: dict) -> ToolResult:
        extra = sorted(set(args) - {"solved", "note"})
        solved, note = args.get("solved"), args.get("note", "")
        if extra or not (solved is None or isinstance(solved, bool)) or not isinstance(note, str):
            return ToolResult("error: end_run takes solved (true/false/null) and note (string)")
        run_id = ctx.run_id
        if not run_id:
            return ToolResult("error: no open run; call start_run first")
        try:
            ended = ctx.robot.end_run({"solved": solved, "note": note, "judge": "mcp-client"})
        except Exception as exc:  # noqa: BLE001
            return ToolResult(f"error: {exc}")
        done = "ended" if ended is not False else "had already ended; its first verdict is kept"
        try:
            _clear_run(ctx)
        except Exception as exc:  # noqa: BLE001 - verdict is written; only the kernel failed
            return ToolResult(f"run {run_id} {done}, but the code kernel could not restart: {exc}")
        return ToolResult(f"run {run_id} {done}")

    tools = [*build_tools(ctx), Tool(START_RUN.name, START_RUN.description, START_RUN.schema, start_run),
             Tool(END_RUN.name, END_RUN.description, END_RUN.schema, end_run)]
    by_name = {t.name: t for t in tools}

    async def on_list_tools(_ctx: ServerRequestContext, _params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(name=t.name, description=t.description, input_schema=t.schema)
            for t in tools])

    async def on_call_tool(_ctx: ServerRequestContext,
                           params: types.CallToolRequestParams) -> types.CallToolResult:
        tool = by_name.get(params.name)
        if tool is None:
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=f"error: unknown tool {params.name!r}")],
                is_error=True)
        # blocking handlers (moves, code) run off the event loop; arguments are passed untouched
        res = await anyio.to_thread.run_sync(tool.handler, dict(params.arguments or {}))
        if "cannot reach orahd" in res.text:
            res = ToolResult(DOWN, res.images)
        bad = res.text.startswith("error:") or res.text == DOWN
        return types.CallToolResult(content=to_content(res), is_error=bad)

    return Server(
        "orah",
        instructions=("Control a real SO-101 arm. Call start_run before working on a task and "
                      "end_run when done. observe shows the cameras; moves are safety-checked."),
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
        get_tool_input_schema=lambda name: by_name[name].schema if name in by_name else None,
    )


async def _serve(server: Server) -> None:
    from mcp.server.stdio import stdio_server

    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def run_stdio(server: Server) -> None:
    anyio.run(_serve, server)


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)
