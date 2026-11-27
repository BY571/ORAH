import base64
import json
from dataclasses import dataclass, field

import httpx2
import openai
import pytest

from orah.config import AgentCfg
from orah.models import ImagePart, Message, ModelError, ToolCall, make_model

# The openai and anthropic SDKs sit on httpx2, which respx cannot patch, so HTTP is
# mocked with an httpx2.MockTransport injected through make_model(http_client=...).


class Mock:
    def __init__(self, url, json_body=None, status=200):
        self.url, self.json_body, self.status = url, json_body, status
        self.requests: list[httpx2.Request] = []

    def respond(self, request):
        self.requests.append(request)
        assert str(request.url) == self.url
        return httpx2.Response(self.status, json=self.json_body)

    @property
    def client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self.respond))

    def body(self):
        return json.loads(self.requests[0].content)


PNG = b"\x89PNG\r\n\x1a\nfakepng"
B64 = base64.b64encode(PNG).decode()


@dataclass
class FakeTool:
    name: str = "move_to"
    description: str = "Move the arm"
    schema: dict = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {"x": {"type": "number"}},
            "required": ["x"],
        }
    )


def _history():
    return [
        Message(role="system", text="You control an arm."),
        Message(role="user", text="Look", images=[ImagePart("wrist", PNG)]),
        Message(role="assistant", text="ok", tool_calls=[ToolCall("c1", "move_to", {"x": 1})]),
        Message(role="tool", text="done", tool_call_id="c1", images=[ImagePart("overview", PNG)]),
    ]


def _openai_cfg(**kw):
    d = {"kind": "api", "provider": "openai_compat", "model": "m-test", "key_env": "T12_KEY"}
    d.update(kw)
    return AgentCfg(**d)


def _anthropic_cfg(**kw):
    d = {"kind": "api", "provider": "anthropic", "model": "m-test", "key_env": "T12_KEY"}
    d.update(kw)
    return AgentCfg(**d)


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("T12_KEY", "sk-test")


OPENAI_URL = "https://api.openai.com/v1/chat/completions"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def _openai_reply(message):
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": "m-test",
        "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
    }  # fmt: skip


def test_openai_request_shape():
    route = Mock(OPENAI_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    out = make_model(_openai_cfg(), route.client).complete(_history(), [FakeTool()])
    assert out.text == "hi" and out.tool_calls == []
    body = json.loads(route.requests[0].content)
    assert body["model"] == "m-test"
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "move_to",
                "description": "Move the arm",
                "parameters": FakeTool().schema,
            },
        }
    ]
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    url = f"data:image/png;base64,{B64}"
    assert {"type": "image_url", "image_url": {"url": url}} in msgs[1]["content"]
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'
    assert msgs[3]["tool_call_id"] == "c1" and isinstance(msgs[3]["content"], str)
    # tool-result image rides in the following user message
    assert {"type": "image_url", "image_url": {"url": url}} in msgs[4]["content"]
    assert route.requests[0].headers["authorization"] == "Bearer sk-test"


def test_openai_images_after_all_parallel_tool_messages():
    route = Mock(OPENAI_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    msgs = [
        Message(role="assistant", tool_calls=[ToolCall("a", "t", {}), ToolCall("b", "t", {})]),
        Message(role="tool", text="r1", tool_call_id="a", images=[ImagePart("l", PNG)]),
        Message(role="tool", text="r2", tool_call_id="b", images=[ImagePart("l", PNG)]),
    ]
    make_model(_openai_cfg(), route.client).complete(msgs, [])
    body = json.loads(route.requests[0].content)
    assert [m["role"] for m in body["messages"]] == ["assistant", "tool", "tool", "user"]
    assert "tools" not in body


def test_openai_parses_tool_call():
    route = Mock(
        OPENAI_URL,
        _openai_reply(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "move_to", "arguments": '{"x": 0.2}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "move_to", "arguments": "not json"},
                    },
                ],
            }
        ),
    )
    out = make_model(_openai_cfg(), route.client).complete(_history(), [FakeTool()])
    assert out.role == "assistant" and out.text == ""
    assert out.tool_calls[0] == ToolCall("call_1", "move_to", {"x": 0.2})
    assert out.tool_calls[1].args == {"_invalid_arguments": "not json"}


def test_openai_local_uses_endpoint_and_dummy_key(monkeypatch):
    monkeypatch.delenv("T12_KEY")
    route = Mock(
        "http://gym1:8000/v1/chat/completions",
        _openai_reply({"role": "assistant", "content": "local"}),
    )
    cfg = AgentCfg(
        kind="local", provider="openai_compat", model="m", endpoint="http://gym1:8000/v1"
    )
    assert (
        make_model(cfg, route.client).complete([Message(role="user", text="hi")], []).text
        == "local"
    )
    assert route.requests
    assert route.requests[0].headers["authorization"].startswith("Bearer ")


def test_anthropic_request_shape():
    route = Mock(
        ANTHROPIC_URL,
        {
            "id": "m", "type": "message", "role": "assistant", "model": "m-test",
            "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )  # fmt: skip
    out = make_model(_anthropic_cfg(), route.client).complete(_history(), [FakeTool()])
    assert out.text == "hi"
    req = route.requests[0]
    assert "sk-test" in req.headers["authorization"]
    body = json.loads(req.content)
    assert body["max_tokens"] == 4096 and body["model"] == "m-test"
    assert body["system"] == "You control an arm."
    assert body["tools"] == [
        {"name": "move_to", "description": "Move the arm", "input_schema": FakeTool().schema}
    ]
    msgs = body["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    img = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": B64}}
    assert img in msgs[0]["content"]
    assert msgs[1]["content"][1] == {
        "type": "tool_use", "id": "c1", "name": "move_to", "input": {"x": 1},
    }  # fmt: skip
    result = msgs[2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "c1"
    assert img in result["content"]


def test_anthropic_merges_parallel_tool_results_into_one_user_turn():
    route = Mock(
        ANTHROPIC_URL,
        {
            "id": "m", "type": "message", "role": "assistant", "model": "m-test",
            "content": [{"type": "text", "text": "."}], "stop_reason": "end_turn",
            "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )  # fmt: skip
    msgs = [
        Message(role="assistant", tool_calls=[ToolCall("a", "t", {}), ToolCall("b", "t", {})]),
        Message(role="tool", text="r1", tool_call_id="a"),
        Message(role="tool", text="r2", tool_call_id="b"),
        Message(role="user", text="next"),
    ]
    make_model(_anthropic_cfg(), route.client).complete(msgs, [])
    body = json.loads(route.requests[0].content)
    assert [m["role"] for m in body["messages"]] == ["assistant", "user"]
    kinds = [b["type"] for b in body["messages"][1]["content"]]
    assert kinds == ["tool_result", "tool_result", "text"]
    assert "tools" not in body


def test_anthropic_parses_tool_call():
    route = Mock(
        ANTHROPIC_URL,
        {
            "id": "m", "type": "message", "role": "assistant", "model": "m-test",
            "content": [
                {"type": "text", "text": "moving"},
                {"type": "tool_use", "id": "tu_1", "name": "move_to", "input": {"x": 0.3}},
            ],
            "stop_reason": "tool_use", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
    )  # fmt: skip
    out = make_model(_anthropic_cfg(), route.client).complete(_history(), [FakeTool()])
    assert out.text == "moving"
    assert out.tool_calls == [ToolCall("tu_1", "move_to", {"x": 0.3})]


@pytest.mark.parametrize("make_cfg", [_openai_cfg, _anthropic_cfg])
def test_missing_api_key_env_raises_clear_error(monkeypatch, make_cfg):
    monkeypatch.delenv("T12_KEY")
    with pytest.raises(ModelError, match="T12_KEY"):
        make_model(make_cfg())


def test_http_error_propagates():
    route = Mock(OPENAI_URL, {"error": {"message": "bad key"}}, status=401)
    with pytest.raises(openai.AuthenticationError):
        make_model(_openai_cfg(), route.client).complete([Message(role="user", text="x")], [])


def _anthropic_ok():
    return {
        "id": "m", "type": "message", "role": "assistant", "model": "m-test",
        "content": [{"type": "text", "text": "."}], "stop_reason": "end_turn",
        "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1},
    }  # fmt: skip


def _text_blocks(body):
    return [b for m in body["messages"] for b in m["content"] if b["type"] == "text"]


@pytest.mark.parametrize("text", ["", "  \n"])
def test_anthropic_never_sends_an_empty_text_block(text):
    # the API rejects an empty text block; an empty assistant turn (no text, no tool calls)
    # must not end every later request of the run with a 400
    route = Mock(ANTHROPIC_URL, _anthropic_ok())
    msgs = [Message(role="user", text="go"), Message(role="assistant", text=text),
            Message(role="user", text=text),
            Message(role="assistant", text=text, tool_calls=[ToolCall("a", "t", {})]),
            Message(role="tool", text="r", tool_call_id="a")]
    make_model(_anthropic_cfg(), route.client).complete(msgs, [])
    body = route.body()
    assert all(b["text"].strip() for b in _text_blocks(body)), _text_blocks(body)
    assert body["messages"][1]["content"] == [{"type": "text", "text": "(no text)"}]
    assert [b["type"] for b in body["messages"][3]["content"]] == ["tool_use"]


def test_openai_empty_assistant_turn_gets_a_placeholder():
    route = Mock(OPENAI_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    msgs = [Message(role="user", text="go"), Message(role="assistant", text=""),
            Message(role="user", text="more")]
    make_model(_openai_cfg(), route.client).complete(msgs, [])
    assert route.body()["messages"][1] == {"role": "assistant", "content": "(no text)"}
