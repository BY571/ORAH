"""OpenAI-compatible chat completions backend (OpenAI, vLLM, llama.cpp, Ollama...)."""

import json
from typing import Any

import openai

from orah.config import AgentCfg
from orah.models.base import ImagePart, Message, ToolCall, ToolSpec, read_api_key

_LOCAL_DUMMY_KEY = "not-needed"
_IMAGE_NOTE = "(image attached in the next message)"
NO_TEXT = "(no text)"  # an assistant turn with no text and no tool calls (servers reject it)


def _image_parts(images: list[ImagePart]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for img in images:
        if img.label:
            parts.append({"type": "text", "text": f"[{img.label}]"})
        parts.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img.b64()}"}}
        )
    return parts


def _to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # Images from tool results cannot live in tool messages; they go in a user message
    # emitted after the whole run of tool messages answering one assistant turn.
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if pending:
            out.append({"role": "user", "content": list(pending)})
            pending.clear()

    for m in messages:
        if m.role != "tool":
            flush()
        if m.role == "system":
            out.append({"role": "system", "content": m.text})
        elif m.role == "user":
            if m.images:
                content = ([{"type": "text", "text": m.text}] if m.text else []) + _image_parts(
                    m.images
                )
                out.append({"role": "user", "content": content})
            else:
                out.append({"role": "user", "content": m.text})
        elif m.role == "assistant":
            has_text = bool(m.text and m.text.strip())
            content = m.text if has_text else (None if m.tool_calls else NO_TEXT)
            d: dict[str, Any] = {"role": "assistant", "content": content}
            if m.tool_calls:
                d["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
                    }
                    for tc in m.tool_calls
                ]
            out.append(d)
        else:
            text = m.text
            if m.images:
                text = f"{text}\n{_IMAGE_NOTE}".strip()
                pending.append(
                    {"type": "text", "text": f"Images from tool result {m.tool_call_id}:"}
                )
                pending.extend(_image_parts(m.images))
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": text})
    flush()
    return out


def _tool_defs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.schema},
        }
        for t in tools
    ]


class OpenAICompatModel:
    def __init__(self, cfg: AgentCfg, http_client: Any = None) -> None:
        self.cfg = cfg
        key = read_api_key(cfg)
        if cfg.kind == "local":
            self.client = openai.OpenAI(
                base_url=cfg.endpoint, api_key=key or _LOCAL_DUMMY_KEY, http_client=http_client
            )
        else:
            kwargs: dict[str, Any] = {"api_key": key}
            if cfg.endpoint:
                kwargs["base_url"] = cfg.endpoint
            self.client = openai.OpenAI(http_client=http_client, **kwargs)

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        kwargs: dict[str, Any] = {"model": self.cfg.model, "messages": _to_openai(messages)}
        if tools:
            kwargs["tools"] = _tool_defs(tools)
        resp = self.client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            raw = tc.function.arguments or "{}"
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    raise TypeError("arguments are not an object")
            except (ValueError, TypeError):
                args = {"_invalid_arguments": raw}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, args=args))
        return Message(role="assistant", text=msg.content or "", tool_calls=calls)
