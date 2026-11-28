"""OpenAI-compatible chat completions backend (OpenAI, vLLM, llama.cpp, Ollama...)."""

import json
import re
import time
from typing import Any

import openai

from orah.config import AgentCfg
from orah.models.base import ImagePart, Message, ModelError, ToolCall, ToolSpec, read_api_key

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


# A reasoning block some servers leave at the start of the content. The opening tag may be
# missing when the chat template already put it in the prompt.
_THINK = re.compile(r"^\s*(?:<think>)?.*?</think>\s*", re.DOTALL)


def _strip_think(text: str) -> str:
    stripped = text.lstrip()
    if stripped.startswith("<think>") or ("</think>" in text and "<think>" not in text):
        return _THINK.sub("", text, count=1)
    return text


RATE_LIMIT_WAIT_S = 2.0  # before retrying a 429 without a usable Retry-After
MAX_RATE_LIMIT_WAIT_S = 10.0


def _retry_after(exc: openai.APIStatusError) -> float:
    try:
        wait = float(exc.response.headers.get("retry-after", ""))
    except ValueError:
        return RATE_LIMIT_WAIT_S
    return min(max(wait, 0.0), MAX_RATE_LIMIT_WAIT_S)


def _server_message(exc: openai.APIStatusError) -> str:
    """What the server said, without the SDK's "Error code: 400 - " prefix."""
    body = exc.body
    if isinstance(body, dict) and isinstance(body.get("message"), str):
        return body["message"]
    if isinstance(body, str) and body.strip():
        return body.strip()
    return exc.message


class OpenAICompatModel:
    def __init__(self, cfg: AgentCfg, http_client: Any = None, name: str | None = None) -> None:
        self.cfg = cfg
        self.name = name or cfg.model
        key = read_api_key(cfg)
        # retries are done here (once, on connection errors, 429 and 5xx), not by the SDK
        kwargs: dict[str, Any] = {"timeout": cfg.timeout_s, "max_retries": 0, "http_client": http_client}
        if cfg.kind == "local":
            self.client = openai.OpenAI(base_url=cfg.endpoint, api_key=key or _LOCAL_DUMMY_KEY, **kwargs)
        else:
            if cfg.endpoint:
                kwargs["base_url"] = cfg.endpoint
            self.client = openai.OpenAI(api_key=key, **kwargs)

    def list_models(self) -> list[str]:
        return [m.id for m in self.client.models.list()]

    def _create(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self.client.chat.completions.create(**kwargs)
        except openai.APITimeoutError:
            raise  # already waited timeout_s; a second wait helps nobody
        except openai.RateLimitError as exc:
            time.sleep(_retry_after(exc))
            return self.client.chat.completions.create(**kwargs)
        except (openai.APIConnectionError, openai.InternalServerError):
            return self.client.chat.completions.create(**kwargs)

    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message:
        kwargs: dict[str, Any] = {"model": self.cfg.model, "messages": _to_openai(messages)}
        if tools:
            kwargs["tools"] = _tool_defs(tools)
        if self.cfg.max_tokens is not None:
            kwargs["max_tokens"] = self.cfg.max_tokens
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        if self.cfg.extra_body:
            kwargs["extra_body"] = self.cfg.extra_body
        try:
            resp = self._create(kwargs)
        except openai.APIStatusError as exc:
            if exc.status_code not in (400, 422):
                raise
            raise ModelError(
                f"the server answered {exc.status_code}: {_server_message(exc)} (agent {self.name}, "
                f"model {self.cfg.model} at {self.cfg.endpoint or 'the API'}). Run "
                f"`orah model check {self.name}` to test chat, tool calls and image input"
            ) from exc
        out = _parse(resp)
        if _empty_turn(resp, out):
            # TensorFold #76: a control token in the reasoning ends the turn with no answer;
            # one retry without thinking
            retry = dict(kwargs, extra_body=_merge(self.cfg.extra_body, _NO_THINKING))
            first = out.usage
            out = _parse(self._create(retry))
            out.usage = _add_usage(first, out.usage)
        return out


def _add_usage(a: dict[str, int] | None, b: dict[str, int] | None) -> dict[str, int] | None:
    if a is None or b is None:
        return a or b
    return {k: a.get(k, 0) + b.get(k, 0) for k in ("input", "output")}


_NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}


def _merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """A copy of `base` with `extra` merged in, nested dicts merged key by key."""
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _empty_turn(resp: Any, out: Message) -> bool:
    return (resp.choices[0].finish_reason in ("stop", "length")
            and not out.text.strip() and not out.tool_calls)


def _parse(resp: Any) -> Message:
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
    # reasoning_content (vLLM, llama.cpp, TensorFold) is not the reply: metadata, never replayed
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    u = getattr(resp, "usage", None)
    usage = ({"input": int(u.prompt_tokens or 0), "output": int(u.completion_tokens or 0)}
             if u is not None and getattr(u, "prompt_tokens", None) is not None else None)
    return Message(role="assistant", text=_strip_think(msg.content or ""), tool_calls=calls,
                   reasoning=reasoning if isinstance(reasoning, str) and reasoning else None,
                   usage=usage)
