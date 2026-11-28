"""Shared tool registry: the tools ORAH's agent loop and the MCP adapter both offer models.

Names, schemas and descriptions here are what models see. Handlers never raise: any failure
becomes `ToolResult(text="error: ...")`. There is deliberately no resume tool (R31): only the
operator clears a stop.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from orah.config import OrahConfig
from orah.library import Library

__all__ = ["Tool", "ToolContext", "ToolResult", "build_tools"]

RESUME_HINT = (
    "you cannot clear this; tell the operator what happened and call finish "
    "(the operator must resume the arm)"
)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SAFETY = (
    "Every move is safety-checked by the daemon (joint limits, table, workspace, speed "
    "caps) and may be rejected; a rejection is returned as text with the reason, not as an error."
)
MAX_CELL_TIMEOUT_S = 600  # longest explicit run_python timeout_s
SLOW = (
    "Moves are capped by joint speed and gripper tip speed, so low `speed` values and recovery "
    "moves near the table can take tens of seconds or minutes."
)
FRAME = "Positions are in metres in the robot base frame (x forward, y left, z up)."
SPEED = {"type": "number", "description": "Speed scale in (0, 1], default 1.0."}


@dataclass
class ToolResult:
    text: str
    images: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (label, RGB uint8)


@dataclass
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[[dict], ToolResult]


@dataclass
class ToolContext:
    robot: Any
    cams: Any
    session: Any
    library: Library
    cfg: OrahConfig
    run_id: str | None


class _Bad(Exception):
    """Invalid arguments from the model; reported as error text."""


def _schema(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or []}


def _to_num(v: Any, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise _Bad(f"{key} must be a number")
    try:
        f = float(v)
    except ValueError:
        raise _Bad(f"{key} must be a number, got {v!r}") from None
    if not math.isfinite(f):
        raise _Bad(f"{key} must be finite, got {v!r}")
    return f


def _num(args: dict, key: str, default: float | None = None) -> float:
    return _to_num(args.get(key, default), key)


def _str(args: dict, key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v:
        raise _Bad(f"{key} must be a non-empty string")
    return v


def _tags(args: dict) -> list[str]:
    v = args.get("tags", [])
    if not isinstance(v, list) or not all(isinstance(t, str) for t in v):
        raise _Bad("tags must be a list of strings")
    return v


def _safe(fn: Callable[[dict], ToolResult], allowed: set[str]) -> Callable[[dict], ToolResult]:
    def handler(args: dict) -> ToolResult:
        try:
            args = args if isinstance(args, dict) else {}
            if "_invalid_arguments" in args:
                raw = str(args["_invalid_arguments"])[:200]
                return ToolResult(
                    f"error: your arguments were not valid JSON: {raw}; resend them")
            extra = sorted(set(args) - allowed)
            if extra:
                return ToolResult(
                    f"error: unknown argument(s) {', '.join(extra)}; "
                    f"allowed: {', '.join(sorted(allowed)) or 'none'}")
            return fn(args)
        except Exception as exc:  # noqa: BLE001 - handlers never raise
            return ToolResult(f"error: {exc}")

    return handler


def _move_text(res: Any) -> ToolResult:
    status, reason = res.status, res.reason
    text = f"move {status}" + (f": {reason}" if reason else "")
    if status == "rejected":
        text += " (the arm did not move; adjust the target and try again)"
    elif status == "error":
        text += (" (the move failed part way; call robot_state to see where the arm is "
                 "before moving again)")
    elif status in ("stopped", "watchdog"):
        text += f". The arm halted and holds; {RESUME_HINT}."
    if res.final_joints:
        text += "\nfinal joints (degrees, gripper 0-100): " + json.dumps(
            {k: round(v, 2) for k, v in res.final_joints.items()}
        )
    if getattr(res, "tip_xyz", None):
        text += f"\ngripper tip now at (metres, base frame): {res.tip_xyz}"
    return ToolResult(text)


def build_tools(ctx: ToolContext) -> list[Tool]:
    def observe(args: dict) -> ToolResult:
        have = ctx.cams.names()
        want = args.get("cameras")
        if isinstance(want, str):
            want = [want]
        if not want:
            want = None
        if want is not None and not (isinstance(want, list) and all(isinstance(c, str) for c in want)):
            raise _Bad("cameras must be a list of camera names")
        names = have if want is None else [c for c in want if c in have]
        notes = [f"unknown camera {c!r} (available: {', '.join(have)})"
                 for c in (want or []) if c not in have]
        images = []
        for name in names:
            try:
                images.append((name, ctx.cams.grab(name)))
            except Exception as exc:  # noqa: BLE001 - one bad camera must not hide the others
                notes.append(f"camera {name!r} failed: {exc}")
        head = f"{len(images)} image(s): {', '.join(n for n, _ in images)}" if images else "no images"
        return ToolResult("\n".join([head, *notes]), images)

    def robot_state(args: dict) -> ToolResult:
        s = ctx.robot.state()
        pose = s["ee_pose"]
        lines = [
            "joints (degrees, gripper 0 closed to 100 open): "
            + json.dumps({k: round(v, 2) for k, v in s["joints"].items()}),
            f"gripper tip xyz (metres, base frame): {json.dumps(pose['xyz'])}"
            + (f", rpy (radians): {json.dumps(pose['rpy'])}" if pose.get("rpy") else ""),
            f"moving: {s.get('moving')}, torque: {s.get('torque')}",
        ]
        if s.get("stop_latched") and s.get("latched_by") == "code-session":
            lines.append("STOPPED by the timeout of your last run_python cell: your next "
                         "run_python cell resumes the arm by itself (move tools are refused "
                         "until then); give cells that move enough timeout_s")
        elif s.get("stop_latched"):
            lines.append(f"STOPPED ({s.get('stop_reason')}): {RESUME_HINT}")
        return ToolResult("\n".join(lines))

    def move_joints(args: dict) -> ToolResult:
        joints = args.get("joints")
        if not isinstance(joints, dict) or not joints:
            raise _Bad("joints must be an object like {\"shoulder_pan\": 10}")
        for k in joints:
            if k not in JOINTS:
                raise _Bad(f"bad joint {k!r}: names are {', '.join(JOINTS)}")
        vals = {k: _to_num(v, k) for k, v in joints.items()}
        return _move_text(ctx.robot.move_joints(speed=_num(args, "speed", 1.0), **vals))

    def move_to(args: dict) -> ToolResult:
        rpy = [args.get(k) for k in ("roll", "pitch", "yaw")]
        if any(v is not None for v in rpy) and any(v is None for v in rpy):
            raise _Bad("give all of roll, pitch, yaw, or none of them")
        kw = {} if rpy[0] is None else {k: _num(args, k) for k in ("roll", "pitch", "yaw")}
        return _move_text(ctx.robot.move_to(
            _num(args, "x"), _num(args, "y"), _num(args, "z"),
            speed=_num(args, "speed", 1.0), **kw))

    def move_delta(args: dict) -> ToolResult:
        if not any(k in args for k in ("dx", "dy", "dz")):
            raise _Bad("give at least one of dx, dy, dz")
        return _move_text(ctx.robot.move_delta(
            _num(args, "dx", 0.0), _num(args, "dy", 0.0), _num(args, "dz", 0.0),
            speed=_num(args, "speed", 1.0)))

    def gripper(args: dict) -> ToolResult:
        return _move_text(ctx.robot.gripper(_num(args, "opening")))

    def home(args: dict) -> ToolResult:
        return _move_text(ctx.robot.home())

    def stop(args: dict) -> ToolResult:
        ctx.robot.stop()
        return ToolResult(f"stopped: the arm halted and holds with torque on; {RESUME_HINT}.")

    def run_python(args: dict) -> ToolResult:
        code = _str(args, "code")
        timeout = args.get("timeout_s")
        if timeout is not None:
            timeout = _num(args, "timeout_s")
            if not 1 <= timeout <= MAX_CELL_TIMEOUT_S:
                raise _Bad(f"timeout_s must be between 1 and {MAX_CELL_TIMEOUT_S}")
        res = ctx.session.run(code, timeout)
        parts = [res.stdout] if res.stdout else []
        if res.error:
            parts.append(f"error:\n{res.error}")
        if res.timed_out:
            parts.append("(the cell timed out and was interrupted)")
        if res.images:
            parts.append(f"{len(res.images)} image(s) shown")
        text = "\n".join(parts) or "(no output)"
        return ToolResult(text, [(f"image {i}", im) for i, im in enumerate(res.images, 1)])

    def list_compute(args: dict) -> ToolResult:
        lines = [
            f"{n}: {c.kind}, reach: {c.reach}, use: {', '.join(c.use)}"
            + (f", {c.description}" if c.description else "")
            for n, c in ctx.cfg.compute.items()
        ] or ["no compute resources configured"]
        lines.append("Dispatching jobs to these machines is not supported yet; this list is "
                     "informational.")
        return ToolResult("\n".join(lines))

    def search_library(args: dict) -> ToolResult:
        hits = ctx.library.search(_str(args, "query"))
        if not hits:
            return ToolResult("no matches in the library")
        lines = []
        for e in hits:
            judged = [u for u in e.uses if u.get("solved") is not None]
            ok = sum(bool(u["solved"]) for u in judged)
            used = f", solved {ok}/{len(judged)} judged uses" if judged else ""
            desc = f": {e.description}" if e.description else ""
            lines.append(f"{e.kind} {e.name}{desc} [tags: {', '.join(e.tags)}]{used}")
        return ToolResult("\n".join(lines))

    def read_entry(args: dict) -> ToolResult:
        name = _str(args, "name")
        try:
            e = ctx.library.read(name)
        except KeyError as exc:
            raise _Bad(f"no library entry {name!r} ({exc})") from None
        head = f"{e.kind} {e.name}" + (f": {e.description}" if e.description else "")
        return ToolResult(f"{head}\n\n{e.body}")

    def save_skill(args: dict) -> ToolResult:
        e = ctx.library.save_skill(_str(args, "name"), _str(args, "code"),
                                   _str(args, "description"), _tags(args), ctx.run_id)
        return ToolResult(
            f"saved skill {e.name}. Use it with `from orah_lib import {e.name}` in run_python; "
            "re-import it, because names imported earlier still hold the old code.")

    def save_note(args: dict) -> ToolResult:
        append = args.get("append", False)
        if not isinstance(append, bool):
            raise _Bad("append must be true or false")
        e = ctx.library.save_note(_str(args, "name"), _str(args, "text"), _tags(args),
                                  ctx.run_id, append=append)
        how = "added to" if append else "saved"
        return ToolResult(f"{how} note {e.name} ({len(e.body):,} characters); read it back "
                          "with read_entry.")

    def finish(args: dict) -> ToolResult:
        return ToolResult(f"finished: {_str(args, 'summary')}")

    cam_prop = {"type": "array", "items": {"type": "string"},
                "description": "Camera names to capture; omit for all cameras."}
    rpy = {k: {"type": "number", "description": f"{k} in radians (optional, see above)."}
           for k in ("roll", "pitch", "yaw")}
    tags = {"type": "array", "items": {"type": "string"}, "description": "Search tags."}
    specs: list[tuple[str, str, dict, Callable]] = [
        ("observe", ("Capture one RGB image per camera and return them. Call this to see the "
         "scene before and after moving."),
         _schema({"cameras": cam_prop}), observe),
        ("robot_state", ("Read the current joint angles (degrees, gripper 0 closed to 100 open), "
         "the gripper tip position (metres, robot base frame) and whether the arm is stopped."),
         _schema({}), robot_state),
        ("move_joints", ("Move the arm to absolute joint angles in degrees (gripper 0 closed to "
         f"100 open). Joints: {', '.join(JOINTS)}; unlisted joints keep their value. {SAFETY} "
         f"{SLOW} Blocks until the move ends and returns done, rejected, stopped, watchdog or error."),
         _schema({"joints": {"type": "object", "description": "Joint name to degrees.",
                             "additionalProperties": {"type": "number"}}, "speed": SPEED},
                 ["joints"]), move_joints),
        ("move_to", (f"Move the gripper tip to x, y, z. {FRAME} Orientation is optional: give all "
         "three of roll, pitch, yaw (radians) or none of them (position only); giving only some "
         f"is an error. {SAFETY} {SLOW} Blocks until the move ends and returns done, rejected, "
         "stopped, watchdog or error."),
         _schema({"x": {"type": "number", "description": "metres, forward"},
                                  "y": {"type": "number", "description": "metres, left"},
                                  "z": {"type": "number", "description": "metres, up"},
                                  **rpy, "speed": SPEED}, ["x", "y", "z"]), move_to),
        ("move_delta", (f"Move the gripper tip by a relative offset. {FRAME} {SAFETY} {SLOW}"),
         _schema({"dx": {"type": "number", "description": "metres, forward"},
                  "dy": {"type": "number", "description": "metres, left"},
                  "dz": {"type": "number", "description": "metres, up"}, "speed": SPEED}),
         move_delta),
        ("gripper", (f"Set the gripper opening: 0 is closed, 100 is fully open. {SAFETY}"),
         _schema({"opening": {"type": "number", "description": "0 (closed) to 100 (open)."}},
                 ["opening"]), gripper),
        ("home", (f"Move the arm to its configured home pose. {SAFETY} {SLOW}"),
         _schema({}), home),
        ("stop", ("After calling this you cannot move again in this run; use it only to halt "
                  "something unsafe, then call finish. It halts the arm immediately and holds "
                  "with torque on; only the operator can clear it."),
         _schema({}), stop),
        ("run_python", ("Run Python in a persistent session: variables survive between calls. "
         "Preloaded: `robot` (move_to, move_joints, gripper, ...), `cams` (grab, grab_all), "
         "`np`, `cv2` and `show(img)` to return an RGB uint8 image to you. Saved skills import "
         "with `from orah_lib import name`. Output is truncated when very long; on timeout the "
         "arm is stopped and the code interrupted. Moves are safety-checked and may be rejected. "
         "timeout_s defaults to the session limit (default 60 s, max 600 s). Code that moves the "
         "arm should pass a timeout_s long enough for its moves (slow moves can take minutes); "
         "a timeout stops the arm."),
         _schema({"code": {"type": "string", "description": "Python source to execute."},
                  "timeout_s": {"type": "number", "description": "Time limit in seconds, 1 to 600; omit for the session default."}},
                 ["code"]), run_python),
        ("list_compute", ("List the extra compute machines configured for this robot. Dispatching "
         "jobs to them is not supported yet."),
         _schema({}), list_compute),
        ("search_library", ("Search saved skills (reusable Python functions) and notes from "
         "earlier runs by keywords."),
         _schema({"query": {"type": "string", "description": "Keywords."}}, ["query"]),
         search_library),
        ("read_entry", ("Read the full source of a saved skill or the text of a note."),
         _schema({"name": {"type": "string"}}, ["name"]), read_entry),
        ("save_skill", ("Save a reusable Python function to the library. The code must define a "
         "function with exactly the given name. Import it later with "
         "`from orah_lib import name`."),
         _schema({"name": {"type": "string", "description": "Python identifier."},
                  "code": {"type": "string"}, "description": {"type": "string"}, "tags": tags},
                 ["name", "code", "description"]), save_skill),
        ("save_note", ("Save a note to the library: a finding, a measurement, a lesson. Notes "
         "are your memory: they outlast your context and reach the inference attempt and later "
         "runs. With append true the text is added to the note; otherwise it replaces it."),
         _schema({"name": {"type": "string", "description": "Identifier, e.g. gripper."},
                  "text": {"type": "string"}, "tags": tags,
                  "append": {"type": "boolean",
                             "description": "Add to the note instead of replacing it."}},
                 ["name", "text"]), save_note),
        ("finish", ("End the run. Call once the task is done or you cannot continue, with a short "
         "summary of what you did and the outcome."),
         _schema({"summary": {"type": "string"}}, ["summary"]), finish),
    ]
    return [Tool(n, d, s, _safe(h, set(s['properties']))) for n, d, s, h in specs]
