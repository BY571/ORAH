"""OpenAI's Responses API (provider "openai"): GPT-6.2 and later refuse tool calls with
reasoning on /v1/chat/completions, so OpenAI's own models go through /v1/responses.

Requests are stateless (store=False). An assistant turn's output items, including its
encrypted reasoning, are kept in `Message.replay` and sent back unchanged, so the model keeps
its reasoning across tool calls and the prefix stays cacheable.
"""

import json
import time
from typing import Any

import openai

from orah.config import AgentCfg
from orah.models.base import ImagePart, Message, ModelError, ToolCall, ToolSpec, read_api_key
from orah.models.openai_compat import _retry_after, _safe, _server_message

_IMAGE_NOTE = "(image attached in the next message)"


def _image_parts(images: list[ImagePart]) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for img in images:
        if img.label:
            parts.append({"type": "input_text", "text": f"[{img.label}]"})
        parts.append({"type": "input_image", "image_url": f"data:image/png;base64,{img.b64()}"})
    return parts


def _to_input(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    """(instructions, input items). Images from tool results go in one user message after the
    run of function_call_output items that answers an assistant turn."""
    instructions: list[str] = []
    out: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        if pending:
            out.append({"role": "user", "content": list(pending)})
            pending.clear()

    for m in messages:
        if m.role != "tool":
            flush()
        if m.role == "system":
            instructions.append(m.text)
        elif m.role == "user":
            content = ([{"type": "input_text", "text": m.text}] if m.text else [])
            out.append({"role": "user", "content": content + _image_parts(m.images)})
        elif m.role == "assistant":
            if m.replay:
                out.extend(m.replay)  # this API's own output items, unchanged
                continue
            if m.text and m.text.strip():
                out.append({"role": "assistant", "content": m.text})
            for tc in m.tool_calls:
                out.append({"type": "function_call", "call_id": tc.id, "name": tc.name,
                            "arguments": json.dumps(tc.args)})
        else:
            text = m.text
            if m.images:
                text = f"{text}\n{_IMAGE_NOTE}".strip()
                pending.append({"type": "input_text",
                                "text": f"Images from tool result {m.tool_call_id}:"})
                pending.extend(_image_parts(m.images))
            out.append({"type": "function_call_output", "call_id": m.tool_call_id,
                        "output": text})
    flush()
    return "\n\n".join(instructions), out


def _tool_defs(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    # strict off: ORAH's schemas have optional fields, which strict mode does not allow
    return [{"type": "function", "name": t.name, "description": t.description,
             "parameters": t.schema, "strict": False} for t in tools]


def _message(resp: Any) -> Message:
    text: list[str] = []
    reasoning: list[str] = []
    calls: list[ToolCall] = []
    for item in resp.output or []:
        if item.type == "message":
            for part in item.content or []:
                if getattr(part, "type", None) == "output_text":
                    text.append(part.text)
                elif getattr(part, "type", None) == "refusal":
                    text.append(f"(the model declined this turn: {part.refusal})")
        elif item.type == "reasoning":
            reasoning += [s.text for s in (item.summary or []) if getattr(s, "text", None)]
        elif item.type == "function_call":
            raw = item.arguments or "{}"
            try:
                args = json.loads(raw)
                if not isinstance(args, dict):
                    raise TypeError("arguments are not an object")
            except (ValueError, TypeError):
                args = {"_invalid_arguments": raw}
            calls.append(ToolCall(id=item.call_id, name=item.name, args=args))
    u = getattr(resp, "usage", None)
    usage = ({"input": int(u.input_tokens or 0), "output": int(u.output_tokens or 0)}
             if u is not None else None)
    replay = [item.model_dump(mode="json", exclude_none=True) for item in resp.output or []]
    return Message(role="assistant", text="".join(text), tool_calls=calls,
                   reasoning="\n\n".join(reasoning) or None, usage=usage, replay=replay)


class OpenAIResponsesModel:
    def __init__(self, cfg: AgentCfg, http_client: Any = None, name: str | None = None) -> None:
        self.cfg = cfg
        self.on_delta: Any = None  # (kind, text) with kind "reasoning" or "text", set by the loop
        self.name = name or cfg.model
        kwargs: dict[str, Any] = {"timeout": cfg.timeout_s, "max_retries": 0,
                                  "http_client": http_client}
        if cfg.endpoint:
            kwargs["base_url"] = cfg.endpoint
        self.client = openai.OpenAI(api_key=read_api_key(cfg), **kwargs)

    def list_models(self) -> list[str]:
        return [m.id for m in self.client.models.list()]

    def _request(self, kwargs: dict[str, Any]) -> Any:
        # always streamed: a long reasoning turn would hit the request timeout otherwise
        with self.client.responses.stream(**kwargs) as stream:
            for ev in stream:
                if self.on_delta is None:
                    continue
                if ev.type == "response.output_text.delta":
                    _safe(self.on_delta, "text", ev.delta)
                elif ev.type == "response.reasoning_summary_text.delta":
                    _safe(self.on_delta, "reasoning", ev.delta)
            return stream.get_final_response()

    def _call(self, kwargs: dict[str, Any]) -> Any:
        # one retry here (connection errors, 429, 5xx), not in the SDK, as for chat completions
        try:
            return self._request(kwargs)
        except openai.APITimeoutError:
            raise
        except openai.RateLimitError as exc:
            time.sleep(_retry_after(exc))
            return self._request(kwargs)
        except (openai.APIConnectionError, openai.InternalServerError):
            return self._request(kwargs)

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        instructions, items = _to_input(messages)
        kwargs: dict[str, Any] = {
            "model": self.cfg.model, "input": items, "store": False,
            "include": ["reasoning.encrypted_content"],  # replayed, since nothing is stored
            "reasoning": {"summary": "auto", **({"effort": self.cfg.effort}
                                                 if self.cfg.effort else {})},
        }
        if instructions:
            kwargs["instructions"] = instructions
        if tools:
            kwargs["tools"] = _tool_defs(tools)
        if self.cfg.max_tokens is not None:
            kwargs["max_output_tokens"] = self.cfg.max_tokens
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body
        try:
            resp = self._call(kwargs)
        except openai.APIStatusError as exc:
            if exc.status_code not in (400, 422):
                raise
            raise ModelError(
                f"the server answered {exc.status_code}: {_server_message(exc)} (agent "
                f"{self.name}, model {self.cfg.model}). Run `orah model check {self.name}` to "
                "test chat, tool calls and image input") from exc
        return _message(resp)
