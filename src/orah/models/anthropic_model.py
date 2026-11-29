"""Anthropic Messages API backend.

Requests stream (so a long answer never meets the SDK's request timeout, and the dashboard
shows the thinking as it is written), run with adaptive thinking summarized for the trace,
and cache the conversation prefix. Each assistant turn's content blocks come back as
`Message.replay` and are sent back unchanged, since the API needs a turn's thinking blocks
with their signatures when it continues from them. Input tokens are counted with the cached
part, so a run's token budget means the same as with any other model.
"""

from typing import Any

import anthropic

from orah.config import AgentCfg
from orah.models.base import ImagePart, Message, ToolCall, ToolSpec, read_api_key

MAX_TOKENS = 32000  # per answer, thinking included
THINKING = {"type": "adaptive", "display": "summarized"}
# models that take server side fallbacks: a declined turn is answered by another model in the
# same request instead of ending the run
FALLBACK_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# The API rejects empty (or whitespace only) text blocks; a turn with nothing else to send
# carries this placeholder. Applied on every conversion, so replays stay identical.
NO_TEXT = "(no text)"


def _text(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text}] if text and text.strip() else []


def _image_blocks(images: list[ImagePart]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for img in images:
        if img.label:
            blocks.append({"type": "text", "text": f"[{img.label}]"})
        blocks.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": img.b64()},
            }
        )
    return blocks


def _to_anthropic(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []

    def add_user(blocks: list[dict[str, Any]]) -> None:
        # Consecutive user turns (tool results then more user content) must be one turn.
        if out and out[-1]["role"] == "user":
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": "user", "content": blocks})

    for m in messages:
        if m.role == "system":
            system_parts.append(m.text)
        elif m.role == "user":
            blocks = _text(m.text) + _image_blocks(m.images)
            add_user(blocks or [{"type": "text", "text": NO_TEXT}])
        elif m.role == "assistant" and m.replay:
            blocks = list(m.replay)
            if not any(b.get("type") in ("text", "tool_use") for b in blocks):
                blocks.append({"type": "text", "text": NO_TEXT})
            out.append({"role": "assistant", "content": blocks})
        elif m.role == "assistant":
            blocks = _text(m.text)
            blocks += [
                {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.args}
                for tc in m.tool_calls
            ]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": NO_TEXT}]})
        else:
            content = _text(m.text) + _image_blocks(m.images)
            block: dict[str, Any] = {"type": "tool_result", "tool_use_id": m.tool_call_id}
            if content:
                block["content"] = content
            # tool_result blocks must precede any other content in the user turn.
            if out and out[-1]["role"] == "user":
                results = [b for b in out[-1]["content"] if b["type"] == "tool_result"]
                rest = [b for b in out[-1]["content"] if b["type"] != "tool_result"]
                out[-1]["content"] = results + [block] + rest
            else:
                out.append({"role": "user", "content": [block]})
    return "\n\n".join(p for p in system_parts if p), out


def _tool_defs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "input_schema": t.schema} for t in tools]


class AnthropicModel:
    def __init__(self, cfg: AgentCfg, http_client: Any = None) -> None:
        self.cfg = cfg
        key = read_api_key(cfg)
        kwargs: dict[str, Any] = {"api_key": key, "timeout": cfg.timeout_s}
        if cfg.endpoint:
            kwargs["base_url"] = cfg.endpoint
        self.client = anthropic.Anthropic(http_client=http_client, **kwargs)
        self.on_delta: Any = None  # (kind, text) with kind "reasoning" or "text", set by the loop

    def list_models(self) -> list[str]:
        return [m.id for m in self.client.models.list()]

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        system, msgs = _to_anthropic(messages)
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens or MAX_TOKENS,
            "messages": msgs,
            "thinking": THINKING,
            "cache_control": {"type": "ephemeral"},
        }
        if self.cfg.effort:
            kwargs["output_config"] = {"effort": self.cfg.effort}
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body
            for key in ("thinking", "output_config"):  # the config wins over the defaults
                if key in self.cfg.extra_body:
                    kwargs.pop(key, None)
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = _tool_defs(tools)
        if self.cfg.model in FALLBACK_MODELS:
            stream = self.client.beta.messages.stream(
                betas=[FALLBACK_BETA], fallbacks="default", **kwargs)
        else:
            stream = self.client.messages.stream(**kwargs)
        with stream as events:
            for ev in events:
                if ev.type == "content_block_delta" and self.on_delta is not None:
                    d = ev.delta
                    if d.type == "thinking_delta" and d.thinking:
                        _safe(self.on_delta, "reasoning", d.thinking)
                    elif d.type == "text_delta" and d.text:
                        _safe(self.on_delta, "text", d.text)
            resp = events.get_final_message()
        return _message(resp)


def _safe(hook: Any, kind: str, text: str) -> None:
    try:
        hook(kind, text)
    except Exception:  # noqa: BLE001, S110 - a display hook never breaks a model call
        pass


def _message(resp: Any) -> Message:
    texts: list[str] = []
    thoughts: list[str] = []
    calls: list[ToolCall] = []
    for block in resp.content:
        if block.type == "text":
            texts.append(block.text)
        elif block.type == "thinking" and block.thinking:
            thoughts.append(block.thinking)
        elif block.type == "tool_use":
            calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input)))
    text = "".join(texts)
    if resp.stop_reason == "refusal" and not text.strip():
        details = getattr(resp, "stop_details", None)
        text = f"(the model declined this turn: {getattr(details, 'category', None) or 'no reason given'})"
    u = getattr(resp, "usage", None)
    usage = None
    if u is not None and getattr(u, "input_tokens", None) is not None:
        cached = int(getattr(u, "cache_read_input_tokens", 0) or 0)
        written = int(getattr(u, "cache_creation_input_tokens", 0) or 0)
        usage = {"input": int(u.input_tokens or 0) + cached + written,
                 "output": int(u.output_tokens or 0)}
    replay = [b.model_dump(mode="json", exclude_none=True) for b in resp.content]
    return Message(role="assistant", text=text, tool_calls=calls, usage=usage,
                   reasoning="\n\n".join(thoughts) or None, replay=replay)
