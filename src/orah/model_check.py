"""`orah model check`: does an agent's model do what ORAH needs (list, chat, tools, images)?"""

import struct
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import anthropic
import openai

from orah.config import AgentCfg
from orah.models import ImagePart, Message, ModelError, ToolCall, make_model

NAMES = ("models", "chat", "tools", "image", "tool image")


@dataclass
class Result:
    name: str
    ok: bool
    detail: str
    latency_s: float | None = None


@dataclass
class _AddTool:
    name: str = "add"
    description: str = "Add two integers and return the sum."
    schema: dict = field(default_factory=lambda: {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    })


@dataclass
class _LookTool:
    name: str = "look"
    description: str = "Take a picture with the camera."
    schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})


def default_http_client() -> Any:
    """The HTTP client handed to the SDKs; None means their own. Tests replace this."""
    return None


def red_square_png(size: int = 96, square: int = 56) -> bytes:
    """A PNG of a solid red square centred on white, written without any image library."""
    lo, hi = (size - square) // 2, (size - square) // 2 + square
    rows = []
    for y in range(size):
        row = bytearray(b"\x00")  # filter type none
        for x in range(size):
            row += b"\xff\x00\x00" if lo <= x < hi and lo <= y < hi else b"\xff\xff\xff"
        rows.append(bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)  # 8 bit RGB
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


def _short(text: str, n: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def _err(exc: Exception) -> str:
    return _short(f"{type(exc).__name__}: {exc}", 200)


def _number(v: Any) -> float | None:
    """2, 2.0 and "2" are all the number 2 (some servers send integer arguments as strings)."""
    if isinstance(v, bool):
        return None
    if isinstance(v, int | float):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


SLOW_S = 60.0  # a check slower than this gets a hint about long thinking


def _timed(name: str, fn: Callable[[], tuple[bool, str]]) -> Result:
    t0 = time.monotonic()
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001 a check reports any failure
        ok, detail = False, _err(exc)
    return Result(name, ok, detail, time.monotonic() - t0)


def run_checks(name: str, cfg: AgentCfg, http_client: Any = None) -> list[Result]:
    """Run the checks against agent `name`; HTTP goes through `http_client` (tests)."""
    http_client = http_client if http_client is not None else default_http_client()
    try:
        model = make_model(cfg, http_client, name=name)
    except ModelError as exc:
        return [Result("setup", False, str(exc))]

    unreachable = False

    def models() -> tuple[bool, str]:
        nonlocal unreachable
        try:
            ids = model.list_models()  # type: ignore[attr-defined]
        except (openai.APIConnectionError, anthropic.APIConnectionError):
            unreachable = True
            raise
        if cfg.model in ids:
            return True, f"{cfg.model} listed"
        return False, f"{cfg.model} not listed; the server has: {', '.join(ids) or 'no models'}"

    def chat() -> tuple[bool, str]:
        out = model.complete([Message(role="user", text="Reply with the single word: pong")], [])
        return bool(out.text.strip()), f"replied {_short(out.text)!r}" if out.text.strip() else "empty reply"

    def tools() -> tuple[bool, str]:
        tool = _AddTool()
        # "then reply with the result": a model that follows instructions literally (GPT-6.2)
        # sends an empty reply after the tool result when told not to answer in text
        ask = [Message(role="user", text="Use the add tool to add 2 and 3 (call the tool, do "
                                         "not compute it yourself), then reply with the result.")]
        out = model.complete(ask, [tool])
        if not out.tool_calls:
            return False, (f"no tool call (replied {_short(out.text)!r}); the server needs tool "
                           "calling turned on, see recipes/README.md")
        call: ToolCall = out.tool_calls[0]
        if call.name != "add" or _number(call.args.get("a")) != 2 or _number(call.args.get("b")) != 3:
            return False, f"wrong call {call.name}({call.args})"
        result = Message(role="tool", text="5", tool_call_id=call.id)
        final = model.complete(ask + [out, result], [tool])
        if "5" not in final.text:
            return False, f"tool result not used (replied {_short(final.text)!r})"
        return True, "add(a=2, b=3) called, result 5 used"

    def image() -> tuple[bool, str]:
        msg = Message(role="user", text="What color is the square in this picture? Answer with one word.",
                      images=[ImagePart("", red_square_png())])
        out = model.complete([msg], [])
        if "red" in out.text.lower():
            return True, f"replied {_short(out.text)!r}"
        return False, f"expected red, replied {_short(out.text)!r}"

    def tool_image() -> tuple[bool, str]:
        # camera images reach the agent in tool results; how they are laid out there differs
        # by provider and by the agent's tool_images setting
        tool = _LookTool()
        ask = [Message(role="user", text="Call the look tool, then tell me the color of the square "
                                         "in the picture. Answer with one word.")]
        out = model.complete(ask, [tool])
        if not out.tool_calls or out.tool_calls[0].name != "look":
            return False, f"no look call (replied {_short(out.text)!r})"
        result = Message(role="tool", text="picture taken", tool_call_id=out.tool_calls[0].id,
                         images=[ImagePart("camera", red_square_png())])
        final = model.complete(ask + [out, result], [tool])
        if "red" in final.text.lower():
            return True, f"replied {_short(final.text)!r}"
        return False, f"expected red, replied {_short(final.text)!r}"

    results = [_timed("models", models)]
    for check_name, fn in (("chat", chat), ("tools", tools), ("image", image),
                           ("tool image", tool_image)):
        if unreachable:
            results.append(Result(check_name, False, "not run, the server is unreachable"))
        else:
            results.append(_timed(check_name, fn))
    return results


def format_results(results: Iterable[Result]) -> str:
    results = list(results)
    lines = []
    for r in results:
        ms = "" if r.latency_s is None else f"{r.latency_s * 1000:.0f} ms"
        lines.append(f"{'ok' if r.ok else 'FAIL':<5} {r.name:<10} {ms:>9}  {r.detail}")
    slow = [r.name for r in results if r.latency_s is not None and r.latency_s > SLOW_S]
    if slow:
        lines.append(f"hint: {', '.join(slow)} took over {SLOW_S:.0f} s, likely long thinking. Set "
                     "extra_body: {thinking_budget: 4096} and max_tokens: 8192 for this agent "
                     "(see recipes/dgx-spark-qwen3.8-flash-next.md)")
    return "\n".join(lines)
