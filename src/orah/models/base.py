"""Provider-neutral message types and the ChatModel protocol."""

import base64
import os
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from orah.config import AgentCfg


class ModelError(Exception):
    """Raised for model backend configuration problems (missing key, bad setup)."""


@dataclass
class ImagePart:
    label: str
    png: bytes

    def b64(self) -> str:
        return base64.b64encode(self.png).decode("ascii")


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    text: str = ""
    images: list[ImagePart] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    reasoning: str | None = None  # the model's thinking: kept in the transcript, never sent back
    usage: dict[str, int] | None = None  # {"input": n, "output": n} tokens of this model call
    # what the provider needs back unchanged in later requests (Anthropic: the assistant
    # turn's content blocks, thinking and its signature included); never shown or logged
    replay: Any = None


class ToolSpec(Protocol):
    """Anything the model can be offered as a tool."""

    name: str
    description: str
    schema: dict[str, Any]  # JSON schema, type object


class ChatModel(Protocol):
    def complete(self, messages: list[Message], tools: list[ToolSpec]) -> Message: ...


def read_api_key(cfg: AgentCfg) -> str | None:
    """Return the key from the env var named by cfg.key_env, or None if unset and optional."""
    if cfg.key_env:
        key = os.environ.get(cfg.key_env)
        if key:
            return key
        if cfg.kind == "api":
            raise ModelError(
                f"environment variable {cfg.key_env} is not set "
                f"(needed for the API key of this agent's {cfg.provider} model)"
            )
    return None


def make_model(cfg: AgentCfg, http_client: Any = None, name: str | None = None) -> ChatModel:
    """The backend for one agent; `name` (the agent's key in the config) is used in errors."""
    if cfg.provider == "anthropic":
        from orah.models.anthropic_model import AnthropicModel

        return AnthropicModel(cfg, http_client)
    if cfg.provider == "openai":
        from orah.models.openai_responses import OpenAIResponsesModel

        return OpenAIResponsesModel(cfg, http_client, name=name)
    from orah.models.openai_compat import OpenAICompatModel

    return OpenAICompatModel(cfg, http_client, name=name)
