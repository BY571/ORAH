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

from orah.sdk import OrahError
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


def to_content(res: ToolResult) -> list[types.TextContent | types.ImageContent]:
    out: list[types.TextContent | types.ImageContent] = [
        types.TextContent(type="text", text=res.text)]
    for _label, rgb in res.images:
        arr = np.ascontiguousarray(rgb)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        if not ok:
            out.append(types.TextContent(type="text", text="error: could not encode an image"))
            continue
        data = base64.b64encode(buf.tobytes()).decode("ascii")
        out.append(types.ImageContent(type="image", data=data, mime_type="image/png"))
    return out


def _retarget(ctx: ToolContext, run_id: str | None) -> None:
    ctx.robot.run_id = run_id
    ctx.cams.run_id = run_id
    ctx.run_id = run_id
    s = ctx.session
    s.run_id = run_id
    http = getattr(s, "_http", None)
    if http is not None:  # CodeSession's own daemon calls (stop/resume, cell log)
        if run_id:
            http.headers["X-Orah-Run"] = run_id
        else:
            http.headers.pop("X-Orah-Run", None)
    if getattr(s, "_km", True) is not None:  # fresh kernel: code in it logs to the new run
        s.restart()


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
            run_id = ctx.robot._json("POST", "/runs", json={
                "task": task, "agent": "mcp", "client": ctx.robot.client})["run_id"]
            _retarget(ctx, run_id)
        except OrahError as exc:
            return ToolResult(f"error: {exc}")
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
            ctx.robot._json("POST", f"/runs/{run_id}/end", json={
                "verdict": {"solved": solved, "note": note, "judge": "mcp-client"}})
            _retarget(ctx, None)
        except Exception as exc:  # noqa: BLE001
            return ToolResult(f"error: {exc}")
        return ToolResult(f"run {run_id} ended")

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
        return types.CallToolResult(content=to_content(res))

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


