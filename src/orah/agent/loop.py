"""AgentLoop: model turns and tool calls until a stop tool, a halt or the step limit.

A halt is the stop tool, a move that returned stopped/watchdog, MAX_MOVE_ERRORS consecutive
move errors, a failed model call (reason "model error: ..."), or whatever `halt_check`
reports; the engine then pauses for the operator.

Every message is appended to a JSONL transcript (images stored as frame files next to it).
At most `max_images_in_context` images are sent to the model, old ones dropped in steps (see
`_context`) and replaced by a text note with their path, and each tool result's text is cut to its head and tail
(MAX_RESULT_CHARS, with a marker naming the transcript), so long runs do not overflow the
context. The transcript keeps everything in full, including the model's reasoning, which is
never sent back to the model.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic
import cv2
import numpy as np
import openai

from orah.models import ImagePart, Message, ModelError
from orah.secrets import redact
from orah.tools import Tool, ToolResult

__all__ = ["MODEL_ERROR", "AgentLoop", "LoopOutcome", "encode_frame"]

MAX_SIDE = 640
NO_TOOL_NUDGE = "No tool call in your last message. To continue, call a tool."
HALTED_MOVE = re.compile(r"^move (stopped|watchdog)\b")
MOVE_RESULT = re.compile(r"^move (\w+)\b")
MAX_MOVE_ERRORS = 2  # consecutive move "error" results that halt the loop (R50)
MODEL_ERROR = "model error"  # prefix of a halt reason when the model call failed
# a failed model call (server down, timeout, rejected request) pauses the run, not ends it
_MODEL_ERRORS = (ModelError, openai.APIError, anthropic.APIError)
NO_TURN_LIMIT = 1_000_000  # a turn limit this high is off: the budget line leaves it out
MAX_RESULT_CHARS = 8_000  # of each tool result's text in the model context (full in transcript)


@dataclass
class LoopOutcome:
    """kind: "tool" (a stop tool was called: returned, not executed), "max_steps",
    "interrupted" (should_stop) or "halted" (the arm was stopped; args = {"reason": ...})."""

    kind: str
    tool_name: str | None = None
    args: dict | None = None
    steps: int = 0
    call_id: str | None = None


@dataclass
class _Frame(ImagePart):
    path: str = ""  # relative to the transcript's folder


def encode_frame(rgb: np.ndarray, max_side: int = MAX_SIDE) -> bytes:
    """RGB uint8 -> PNG bytes, downscaled so the long side is at most `max_side`."""
    arr = np.ascontiguousarray(rgb)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    scale = max_side / max(arr.shape[:2])
    if scale < 1:
        size = (max(1, round(arr.shape[1] * scale)), max(1, round(arr.shape[0] * scale)))
        arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("could not encode an image")
    return buf.tobytes()


LIVE_EVERY_S = 0.25  # live reasoning updates to the dashboard, at most this often
LIVE_CAP = 40000  # characters of reasoning and text shown per turn


def _short(v: Any, key: str = "") -> Any:
    limit = LIVE_CAP if key in ("code", "text") else 300
    if isinstance(v, str):
        return v if len(v) <= limit else v[:limit] + f"... ({len(v)} chars)"
    if isinstance(v, dict):
        return {k: _short(x, k) for k, x in v.items()}
    if isinstance(v, list):
        return [_short(x) for x in v[:20]]
    return v


def _halt_reason(name: str, res: ToolResult) -> str | None:
    if name == "stop":
        return "the agent called the stop tool"
    if HALTED_MOVE.match(res.text):
        return res.text.split("\n", 1)[0]
    return None


class AgentLoop:
    def __init__(
        self,
        model: Any,
        tools: list[Tool],
        transcript_path: Path,
        max_steps: int = 40,
        max_images_in_context: int = 6,
        on_event: Callable[[str, dict], None] | None = None,
        *,
        system: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        halt_check: Callable[[str, ToolResult], str | None] | None = None,
        inbox: Callable[[], list[str]] | None = None,
        status: Callable[[], str | None] | None = None,
        reminder: Callable[[], str | None] | None = None,
    ):
        self.model = model
        self.tools = list(tools)
        self.by_name = {t.name: t for t in self.tools}
        self.transcript_path = Path(transcript_path)
        self.folder = self.transcript_path.parent
        self.frames_dir = self.folder / "agent_frames"
        self.max_steps = max_steps
        self.max_images = max_images_in_context
        self.on_event = on_event
        self.should_stop = should_stop
        self.halt_check = halt_check
        self.inbox = inbox  # operator messages waiting for the next model turn
        self.status = status  # e.g. the run's token use, shown after each turn's results
        self.reminder = reminder  # e.g. the agent's own notes, given back every few turns
        self.messages: list[Message] = []
        self.step = 0  # model turns so far, across step_until calls (labels frames)
        self._pending: tuple[str, list[str]] | None = None  # (call id, skipped call ids)
        self._move_errors = 0  # consecutive move results with status "error"
        self.folder.mkdir(parents=True, exist_ok=True)
        if system:
            self._add(Message(role="system", text=system))
            self._emit("prompt", {"role": "system", "text": system[:20000]})

    def _live_delta(self):
        """A model `on_delta` hook: reasoning and words as they arrive, sent at most every
        LIVE_EVERY_S as a "live_delta" event (display only; the final message follows)."""
        buf: dict[str, list[str]] = {"reasoning": [], "text": []}
        last = [0.0]

        def on_delta(kind: str, piece: str) -> None:
            buf.setdefault(kind, []).append(piece)
            now = time.monotonic()
            if now - last[0] >= LIVE_EVERY_S:
                last[0] = now
                for k, parts in buf.items():
                    if parts:
                        self._emit("live_delta", {"kind": k, "text": "".join(parts)})
                        parts.clear()

        return on_delta

    # ---- public --------------------------------------------------------------------------

    def add_user_message(self, text: str) -> None:
        self._flush_pending()
        self._add(Message(role="user", text=text))
        self._emit("prompt", {"role": "user", "text": text[:20000]})

    def answer(self, outcome: LoopOutcome, text: str) -> None:
        """Give the result for the stop tool `outcome` returned (sent with the next turn)."""
        if self._pending and self._pending[0] == outcome.call_id:
            self._flush_pending(text)

    def step_until(self, stop_tools: set[str]) -> LoopOutcome:
        self._flush_pending()
        steps = 0
        while True:
            if self.should_stop and self.should_stop():
                return LoopOutcome("interrupted", steps=steps)
            if steps >= self.max_steps:
                return LoopOutcome("max_steps", steps=steps)
            for note in (self.inbox() if self.inbox else []):
                # between turns every tool call has its result, so a user message fits here
                self._add(Message(role="user", text=f"[message from the operator] {note}"))
                self._emit("prompt", {"role": "operator", "text": note[:20000]})
            text = self.reminder() if self.reminder else None
            if text:
                self._add(Message(role="user", text=text))
                self._emit("prompt", {"role": "user", "text": text[:20000]})
            try:
                self._emit("model_wait", {"step": self.step + 1})
                if hasattr(self.model, "on_delta"):
                    self.model.on_delta = self._live_delta()
                msg = self.model.complete(self._context(), self.tools)
            except _MODEL_ERRORS as exc:
                reason = f"{MODEL_ERROR}: {type(exc).__name__}: {_short(' '.join(str(exc).split()))}"
                return LoopOutcome("halted", args={"reason": reason}, steps=steps)
            steps += 1
            self.step += 1
            if getattr(msg, "usage", None):
                self._emit("usage", dict(msg.usage))
            msg = Message(role="assistant", text=msg.text or "", tool_calls=list(msg.tool_calls),
                          reasoning=getattr(msg, "reasoning", None),
                          replay=getattr(msg, "replay", None))
            self._add(msg)
            if msg.reasoning:
                self._emit("thinking", {"text": msg.reasoning[:LIVE_CAP]})
            if msg.text:
                self._emit("assistant_text", {"text": _short(msg.text, "text")})
            if not msg.tool_calls:
                self._add(Message(role="user", text=NO_TOOL_NUDGE))
                continue
            for i, call in enumerate(msg.tool_calls):
                rest = [c.id for c in msg.tool_calls[i + 1:]]
                if call.name in stop_tools:
                    self._emit("tool_call", {"name": call.name, "args": _short(call.args)})
                    self._pending = (call.id, rest)
                    return LoopOutcome("tool", call.name, call.args, steps, call.id)
                last = i == len(msg.tool_calls) - 1
                res = self._execute(call, (lambda s=steps: self._status_line(s)) if last else None)
                reason = _halt_reason(call.name, res) or self._move_error_halt(res)
                if reason is None and self.halt_check is not None:
                    reason = self.halt_check(call.name, res)
                if reason:
                    self._move_errors = 0  # the operator looks at the arm before it goes on
                    self._skip(rest, f"the arm was stopped ({reason})")
                    return LoopOutcome("halted", call.name, {"reason": reason}, steps, call.id)

    # ---- internals -----------------------------------------------------------------------

    def _move_error_halt(self, res: ToolResult) -> str | None:
        """A failing bus must not be pounded: MAX_MOVE_ERRORS move errors in a row (other
        tools in between do not count) halt the loop for the operator."""
        m = MOVE_RESULT.match(res.text)
        if m is None:
            return None
        self._move_errors = self._move_errors + 1 if m.group(1) == "error" else 0
        if self._move_errors >= MAX_MOVE_ERRORS:
            return (f"{self._move_errors} moves in a row failed with an arm backend error; "
                    "the operator should check the arm and its cable")
        return None

    def _status_line(self, steps: int) -> str:
        """Budget the model can see: model turns left in this phase, plus the caller's status."""
        parts = ([f"turns left in this phase: {max(self.max_steps - steps, 0)}"]
                 if self.max_steps < NO_TURN_LIMIT else [])
        extra = self.status() if self.status else None
        if extra:
            parts.append(extra)
        return "\n[" + "; ".join(parts) + "]" if parts else ""

    def _execute(self, call, suffix: Callable[[], str] | None = None) -> ToolResult:
        self._emit("tool_call", {"name": call.name, "args": _short(call.args)})
        tool = self.by_name.get(call.name)
        if tool is None:
            res = ToolResult(f"error: unknown tool {call.name!r}; available: "
                             f"{', '.join(self.by_name) or 'none'}")
        else:
            try:  # the model's arguments go to the tool untouched (the registry validates)
                res = tool.handler(call.args)
            except Exception as exc:  # noqa: BLE001 - a broken tool must not end the loop
                res = ToolResult(f"error: {exc}")
        # an API key read from a file never reaches the model, the transcript or the page
        res = dataclasses.replace(res, text=redact(res.text))
        frames = []
        for n, (label, rgb) in enumerate(res.images, 1):
            try:
                frames.append(self._save_frame(f"{label} @ step {self.step}", rgb, n))
            except Exception as exc:  # noqa: BLE001
                res = ToolResult(res.text + f"\nimage {label!r} could not be encoded: {exc}")
        self._add(Message(role="tool", text=res.text + (suffix() if suffix else ""), images=frames, tool_call_id=call.id))
        self._emit("tool_result", {"name": call.name, "text": _short(res.text),
                                   "images": [f.path for f in frames]})
        return res

    def _save_frame(self, label: str, rgb: np.ndarray, n: int) -> _Frame:
        png = encode_frame(rgb)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", label.split(" @ ")[0])[:40]
        name = f"{self.transcript_path.stem}_{self.step:04d}_{n}_{safe}.png"
        (self.frames_dir / name).write_bytes(png)
        return _Frame(label, png, f"{self.frames_dir.name}/{name}")

    def _skip(self, call_ids: list[str], why: str) -> None:
        for cid in call_ids:
            self._add(Message(role="tool", text=f"not executed: {why}", tool_call_id=cid))

    def _flush_pending(self, text: str = "(no result)") -> None:
        if self._pending is None:
            return
        call_id, rest = self._pending
        self._pending = None
        self._add(Message(role="tool", text=text, tool_call_id=call_id))
        self._skip(rest, "an earlier call in the same turn ended it")

    def _cap(self, m: Message) -> Message:
        if m.role != "tool" or len(m.text) <= MAX_RESULT_CHARS:
            return m
        marker = (f"\n... [{len(m.text) - MAX_RESULT_CHARS} chars omitted; the full result is "
                  f"in {self.transcript_path.name}] ...\n")
        half = MAX_RESULT_CHARS // 2
        return dataclasses.replace(m, text=m.text[:half] + marker + m.text[-half:])

    def _context(self) -> list[Message]:
        """What the model sees. Old images are dropped in steps of half the image limit, not
        one per turn: between steps the start of the conversation stays byte for byte the
        same, so a provider's prompt cache keeps working (and Anthropic keeps the turn's
        thinking). At most `max_images` images are sent, and never fewer than half of them
        while that many exist."""
        total = sum(len(m.images) for m in self.messages)
        step = max(1, self.max_images // 2)
        over = max(0, total - self.max_images)
        drop = -(-over // step) * step  # rounded up to whole steps
        out: list[Message] = []
        seen = 0
        for m in self.messages:
            m = self._cap(m)
            if m.reasoning:  # the transcript keeps it; the model never gets it back
                m = dataclasses.replace(m, reasoning=None)
            if m.images and seen < drop:
                kept, notes = [], []
                for img in m.images:
                    if seen < drop:
                        notes.append(f"[image {img.label} omitted, see {getattr(img, 'path', '')}]")
                    else:
                        kept.append(img)
                    seen += 1
                text = "\n".join([m.text, *notes]) if m.text else "\n".join(notes)
                m = dataclasses.replace(m, text=text, images=kept)
            else:
                seen += len(m.images)
            out.append(m)
        return out

    def _add(self, m: Message) -> None:
        self.messages.append(m)
        row = {
            "t": time.time(), "role": m.role, "text": m.text,
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in m.tool_calls],
            "tool_call_id": m.tool_call_id,
            "images": [{"label": i.label, "path": getattr(i, "path", "")} for i in m.images],
        }
        if m.reasoning:
            row["reasoning"] = m.reasoning
        with self.transcript_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def _emit(self, kind: str, data: dict) -> None:
        if self.on_event:
            self.on_event(kind, data)
