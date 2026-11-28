"""Anthropic Messages API backend."""

from typing import Any

import anthropic

from orah.config import AgentCfg
from orah.models.base import ImagePart, Message, ToolCall, ToolSpec, read_api_key

MAX_TOKENS = 4096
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

    def list_models(self) -> list[str]:
        return [m.id for m in self.client.models.list()]

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        system, msgs = _to_anthropic(messages)
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens or MAX_TOKENS,
            "messages": msgs,
        }
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = _tool_defs(tools)
        resp = self.client.messages.create(**kwargs)
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in resp.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input)))
        u = getattr(resp, "usage", None)
        usage = ({"input": int(u.input_tokens or 0), "output": int(u.output_tokens or 0)}
                 if u is not None and getattr(u, "input_tokens", None) is not None else None)
        return Message(role="assistant", text="".join(texts), tool_calls=calls, usage=usage)
