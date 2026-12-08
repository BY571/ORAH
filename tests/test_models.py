import base64
import json
from dataclasses import dataclass, field

import httpx2
import openai
import pytest
from anthropic_stream import stream_response

from orah.config import AgentCfg
from orah.models import ImagePart, Message, ModelError, ToolCall, make_model
from orah.models.openai_compat import _to_openai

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


class AMock(Mock):
    """An Anthropic endpoint: the reply streams as server-sent events."""

    def respond(self, request):
        self.requests.append(request)
        assert str(request.url) == self.url
        return stream_response(self.json_body, self.status)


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


def test_local_agents_send_tool_images_inside_the_tool_message():
    route = Mock(LOCAL_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    make_model(_local_cfg(), route.client).complete(_history(), [FakeTool()])
    msgs = json.loads(route.requests[0].content)["messages"]
    # the layout of the Qwen chat templates and TRL rollouts: no extra user turn
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool"]
    url = f"data:image/png;base64,{B64}"
    assert msgs[3]["tool_call_id"] == "c1"
    assert msgs[3]["content"] == [{"type": "text", "text": "done"}, {"type": "text", "text": "[overview]"},
                                  {"type": "image_url", "image_url": {"url": url}}]


def test_inline_tool_images_keep_parallel_results_apart_and_drop_the_note():
    msgs = _to_openai([
        Message(role="assistant", tool_calls=[ToolCall("a", "t", {}), ToolCall("b", "t", {})]),
        Message(role="tool", text="", tool_call_id="a", images=[ImagePart("l", PNG)]),
        Message(role="tool", text="r2", tool_call_id="b"),
    ], inline_tool_images=True)
    assert [m["role"] for m in msgs] == ["assistant", "tool", "tool"]
    assert [p["type"] for p in msgs[1]["content"]] == ["text", "image_url"]  # no empty text part
    assert msgs[2]["content"] == "r2"
    assert "next message" not in json.dumps(msgs)


@pytest.mark.parametrize(("cfg", "want"), [
    ({"kind": "local", "endpoint": "http://x/v1"}, "inline"),
    ({"kind": "api", "key_env": "K"}, "user_message"),
    ({"kind": "local", "endpoint": "http://x/v1", "tool_images": "user_message"}, "user_message"),
    ({"kind": "api", "key_env": "K", "tool_images": "inline"}, "inline"),
])
def test_tool_images_default_by_kind(cfg, want):
    assert AgentCfg(provider="openai_compat", model="m", **cfg).tool_images == want


def test_tool_images_rejects_other_values():
    with pytest.raises(ValueError):
        AgentCfg(kind="local", provider="openai_compat", model="m", endpoint="http://x/v1", tool_images="tool")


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
    route = AMock(ANTHROPIC_URL,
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
    assert body["max_tokens"] == 32000 and body["model"] == "m-test" and body["stream"] is True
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
    route = AMock(ANTHROPIC_URL,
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
    route = AMock(ANTHROPIC_URL,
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
    route = AMock(ANTHROPIC_URL, _anthropic_ok())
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


# --- local model options ------------------------------------------------------------------

LOCAL_URL = "http://spark:8888/v1/chat/completions"


def _local_cfg(**kw):
    d = {"kind": "local", "provider": "openai_compat", "model": "m", "endpoint": "http://spark:8888/v1"}
    d.update(kw)
    return AgentCfg(**d)


def test_timeout_defaults_differ_for_api_and_local():
    assert _openai_cfg().timeout_s == 120
    assert _local_cfg().timeout_s == 600
    assert _local_cfg(timeout_s=30).timeout_s == 30


def test_old_configs_without_the_new_fields_still_load():
    cfg = _local_cfg()
    assert cfg.extra_body == {} and cfg.max_tokens is None and cfg.temperature is None


def test_openai_sends_extra_body_max_tokens_and_temperature():
    route = Mock(LOCAL_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    cfg = _local_cfg(extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                     max_tokens=512, temperature=0.2)
    make_model(cfg, route.client).complete([Message(role="user", text="x")], [])
    body = route.body()
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["max_tokens"] == 512 and body["temperature"] == 0.2


def test_openai_omits_unset_sampling_options():
    route = Mock(LOCAL_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    make_model(_local_cfg(), route.client).complete([Message(role="user", text="x")], [])
    assert "max_tokens" not in route.body() and "temperature" not in route.body()


def test_openai_client_uses_the_configured_timeout():
    model = make_model(_local_cfg(timeout_s=42), Mock(LOCAL_URL).client)
    assert model.client.timeout == 42


def test_anthropic_uses_max_tokens_when_set():
    route = AMock(ANTHROPIC_URL, _anthropic_ok())
    make_model(_anthropic_cfg(max_tokens=100), route.client).complete([Message(role="user", text="x")], [])
    assert route.body()["max_tokens"] == 100


def test_reasoning_content_is_not_the_reply_and_is_not_replayed():
    route = Mock(LOCAL_URL, _openai_reply(
        {"role": "assistant", "content": "answer", "reasoning_content": "secret thoughts"}))
    model = make_model(_local_cfg(), route.client)
    out = model.complete([Message(role="user", text="x")], [])
    assert out.text == "answer" and out.reasoning == "secret thoughts"
    model.complete([Message(role="user", text="x"), out, Message(role="user", text="y")], [])
    assert "secret thoughts" not in route.requests[1].content.decode()


def test_anthropic_never_sends_reasoning():
    route = AMock(ANTHROPIC_URL, {"id": "m", "type": "message", "role": "assistant", "model": "m",
                                 "content": [{"type": "text", "text": "ok"}],
                                 "stop_reason": "end_turn", "usage": {"input_tokens": 1,
                                                                      "output_tokens": 1}})
    past = Message(role="assistant", text="hi", reasoning="secret thoughts")
    make_model(_anthropic_cfg(), route.client).complete(
        [Message(role="user", text="x"), past, Message(role="user", text="y")], [])
    assert "secret thoughts" not in route.requests[0].content.decode()


@pytest.mark.parametrize("content", [
    "<think>plan the move</think>\n\nanswer",
    "  <think>\nplan\nthe move\n</think>answer",
    "plan the move</think>\nanswer",  # templates that open the block in the prompt
])
def test_leading_think_block_is_stripped(content):
    route = Mock(LOCAL_URL, _openai_reply({"role": "assistant", "content": content}))
    out = make_model(_local_cfg(), route.client).complete([Message(role="user", text="x")], [])
    assert out.text == "answer"


def test_think_tags_later_in_the_text_are_kept():
    text = "answer, and <think>this</think> is quoted"
    route = Mock(LOCAL_URL, _openai_reply({"role": "assistant", "content": text}))
    out = make_model(_local_cfg(), route.client).complete([Message(role="user", text="x")], [])
    assert out.text == text


class Flaky:
    """Answers with the given (status or exception) sequence, then a good reply."""

    def __init__(self, failures, reply=None):
        self.failures = list(failures)
        self.reply = reply or _openai_reply({"role": "assistant", "content": "ok"})
        self.calls = 0

    def respond(self, request):
        self.calls += 1
        if self.failures:
            f = self.failures.pop(0)
            if isinstance(f, Exception):
                raise f
            return httpx2.Response(f, json={"error": {"message": "boom"}})
        return httpx2.Response(200, json=self.reply)

    @property
    def client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self.respond))


@pytest.mark.parametrize("failure", [500, 503, httpx2.ConnectError("refused")])
def test_one_retry_on_5xx_or_connection_error(failure):
    server = Flaky([failure])
    out = make_model(_local_cfg(), server.client).complete([Message(role="user", text="x")], [])
    assert out.text == "ok" and server.calls == 2


def test_second_failure_is_raised():
    server = Flaky([500, 500])
    with pytest.raises(openai.InternalServerError):
        make_model(_local_cfg(), server.client).complete([Message(role="user", text="x")], [])
    assert server.calls == 2


def test_client_errors_are_not_retried():
    server = Flaky([400])
    with pytest.raises(ModelError) as info:
        make_model(_local_cfg(), server.client).complete([Message(role="user", text="x")], [])
    assert server.calls == 1
    assert isinstance(info.value.__cause__, openai.BadRequestError)


@pytest.mark.parametrize("tools, images", [(True, True), (False, False)])
def test_a_400_reports_the_server_message_first_without_guessing(tools, images):
    raw = "presence_penalty is not supported by backend 'cuda': send 0 or leave them out"
    route = Mock(LOCAL_URL, {"error": {"message": raw}}, status=400)
    model = make_model(_local_cfg(), route.client, name="qwen-spark")
    msg = Message(role="user", text="x", images=[ImagePart("w", PNG)] if images else [])
    with pytest.raises(ModelError) as info:
        model.complete([msg], [FakeTool()] if tools else [])
    text = str(info.value)
    assert text.startswith(f"the server answered 400: {raw}")
    assert "orah model check qwen-spark" in text
    assert "rejected" not in text  # no guess at what it could not do


@pytest.mark.parametrize("message, word", [
    ('"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set', "tool"),
    ("This model does not support image input", "image"),
])
def test_rejected_tools_or_images_name_the_agent_and_the_check(message, word):
    route = Mock(LOCAL_URL, {"error": {"message": message}}, status=400)
    model = make_model(_local_cfg(), route.client, name="qwen-spark")
    with pytest.raises(ModelError) as info:
        model.complete([Message(role="user", text="x", images=[ImagePart("w", PNG)])], [FakeTool()])
    text = str(info.value)
    assert "qwen-spark" in text and word in text and "orah model check qwen-spark" in text


class Replies:
    """Answers each chat request with the next reply in the list (the last one repeats)."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.bodies: list[dict] = []

    def respond(self, request):
        self.bodies.append(json.loads(request.content))
        reply = self.replies[min(len(self.bodies), len(self.replies)) - 1]
        return httpx2.Response(200, json=reply)

    @property
    def client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self.respond))


def _finish(message, finish_reason):
    reply = _openai_reply(message)
    reply["choices"][0]["finish_reason"] = finish_reason
    return reply


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_empty_turn_is_retried_once_without_thinking(finish_reason):
    # TensorFold #76: a control token in the reasoning ends the turn with empty content
    empty = _finish({"role": "assistant", "content": "", "reasoning_content": "cut"}, finish_reason)
    server = Replies(empty, _openai_reply({"role": "assistant", "content": "answer"}))
    cfg = _local_cfg(extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}, "top_k": 20})
    out = make_model(cfg, server.client).complete([Message(role="user", text="x")], [])
    assert out.text == "answer" and len(server.bodies) == 2
    assert "enable_thinking" not in json.dumps(server.bodies[0])
    retry = server.bodies[1]
    assert retry["chat_template_kwargs"] == {"reasoning_effort": "low", "enable_thinking": False}
    assert retry["top_k"] == 20
    assert cfg.extra_body == {"chat_template_kwargs": {"reasoning_effort": "low"}, "top_k": 20}


def test_empty_turn_is_retried_only_once():
    empty = _finish({"role": "assistant", "content": None}, "stop")
    server = Replies(empty)
    out = make_model(_local_cfg(), server.client).complete([Message(role="user", text="x")], [])
    assert out.text == "" and len(server.bodies) == 2


def test_a_turn_with_only_tool_calls_is_not_retried():
    call = {"id": "c1", "type": "function", "function": {"name": "move_to", "arguments": "{}"}}
    server = Replies(_finish({"role": "assistant", "content": None, "tool_calls": [call]},
                             "tool_calls"))
    out = make_model(_local_cfg(), server.client).complete([Message(role="user", text="x")],
                                                           [FakeTool()])
    assert out.tool_calls and len(server.bodies) == 1


def test_rate_limit_is_retried_once(monkeypatch):
    import orah.models.openai_compat as oc

    monkeypatch.setattr(oc.time, "sleep", lambda _s: None)
    server = Flaky([429])
    out = make_model(_local_cfg(), server.client).complete([Message(role="user", text="x")], [])
    assert out.text == "ok" and server.calls == 2


@pytest.mark.parametrize("headers, wait", [({"retry-after": "3"}, 3.0), ({"retry-after": "60"}, 10.0),
                                           ({}, 2.0), ({"retry-after": "soon"}, 2.0)])
def test_rate_limit_waits_for_retry_after_capped(monkeypatch, headers, wait):
    import orah.models.openai_compat as oc

    slept = []
    monkeypatch.setattr(oc.time, "sleep", slept.append)
    replies = [httpx2.Response(429, json={"error": {"message": "slow down"}}, headers=headers),
               httpx2.Response(200, json=_openai_reply({"role": "assistant", "content": "ok"}))]
    client = httpx2.Client(transport=httpx2.MockTransport(lambda _r: replies.pop(0)))
    out = make_model(_local_cfg(), client).complete([Message(role="user", text="x")], [])
    assert out.text == "ok" and slept == [wait]


def test_5xx_retry_does_not_wait(monkeypatch):
    import orah.models.openai_compat as oc

    slept = []
    monkeypatch.setattr(oc.time, "sleep", slept.append)
    make_model(_local_cfg(), Flaky([500]).client).complete([Message(role="user", text="x")], [])
    assert slept == []


def test_token_usage_is_read_from_both_providers():
    reply = _openai_reply({"role": "assistant", "content": "hi"})
    reply["usage"] = {"prompt_tokens": 120, "completion_tokens": 7, "total_tokens": 127}
    out = make_model(_openai_cfg(), Mock(OPENAI_URL, reply).client).complete(_history(), [])
    assert out.usage == {"input": 120, "output": 7}
    route = AMock(ANTHROPIC_URL, {
        "id": "m", "type": "message", "role": "assistant", "model": "m-test",
        "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
        "stop_sequence": None, "usage": {"input_tokens": 300, "output_tokens": 40}})
    out = make_model(_anthropic_cfg(), route.client).complete(_history(), [])
    assert out.usage == {"input": 300, "output": 40}


def _sse(chunks):
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx2.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def _chunk(delta, finish=None, usage=None):
    c = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        c["usage"] = usage
        c["choices"] = []
    return c


def test_openai_streams_reasoning_and_assembles_the_same_message():
    """With on_delta set the request streams; pieces reach the hook and the final Message has
    the whole reasoning, text, tool call and usage."""
    chunks = [
        _chunk({"role": "assistant", "reasoning_content": "The cube "}),
        _chunk({"reasoning_content": "is green."}),
        _chunk({"content": "Moving."}),
        _chunk({"tool_calls": [{"index": 0, "id": "c9", "type": "function",
                                "function": {"name": "move_to", "arguments": "{\"x\""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ": 0.2}"}}]}, finish="tool_calls"),
        _chunk({}, usage={"prompt_tokens": 50, "completion_tokens": 9, "total_tokens": 59}),
    ]
    seen: list = []
    bodies: list = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return _sse(chunks)

    model = make_model(_openai_cfg(), httpx2.Client(transport=httpx2.MockTransport(respond)))
    model.on_delta = lambda kind, text: seen.append((kind, text))
    out = model.complete([Message(role="user", text="go")], [FakeTool()])
    assert bodies[0]["stream"] is True and bodies[0]["stream_options"] == {"include_usage": True}
    assert seen == [("reasoning", "The cube "), ("reasoning", "is green."), ("text", "Moving.")]
    assert out.reasoning == "The cube is green." and out.text == "Moving."
    assert [(c.id, c.name, c.args) for c in out.tool_calls] == [("c9", "move_to", {"x": 0.2})]
    assert out.usage == {"input": 50, "output": 9}


# ---- Claude: thinking, caching, replay, fallbacks; OpenAI's own API -----------------------

THOUGHT = {"type": "thinking", "thinking": "The cube is left of the jaws.", "signature": "sig-123"}


def _claude_reply(content, usage=None, stop_reason="tool_use", model="m-test"):
    return {"id": "m", "type": "message", "role": "assistant", "model": model,
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": usage or {"input_tokens": 1, "output_tokens": 1}}


def test_claude_requests_summarized_thinking_caching_and_effort():
    route = AMock(ANTHROPIC_URL, _anthropic_ok())
    make_model(_anthropic_cfg(effort="high"), route.client).complete(_history(), [])
    body = route.body()
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["output_config"] == {"effort": "high"}


def test_claude_config_extra_body_replaces_the_thinking_default():
    route = AMock(ANTHROPIC_URL, _anthropic_ok())
    cfg = _anthropic_cfg(extra_body={"thinking": {"type": "enabled", "budget_tokens": 2048}})
    make_model(cfg, route.client).complete(_history(), [])
    assert route.body()["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert "output_config" not in route.body()


def test_claude_thinking_is_the_reasoning_and_its_blocks_go_back_unchanged():
    """The API needs a turn's thinking blocks, signature and all, when it continues from it;
    the summary is the turn's reasoning for the trace."""
    tool_use = {"type": "tool_use", "id": "tu_1", "name": "move_to", "input": {"x": 0.3}}
    route = AMock(ANTHROPIC_URL, _claude_reply([THOUGHT, {"type": "text", "text": "moving"}, tool_use]))
    model = make_model(_anthropic_cfg(), route.client)
    out = model.complete([Message(role="user", text="go")], [FakeTool()])
    assert out.reasoning == THOUGHT["thinking"] and out.text == "moving"
    model.complete([Message(role="user", text="go"), out,
                    Message(role="tool", text="done", tool_call_id="tu_1")], [FakeTool()])
    sent = json.loads(route.requests[1].content)["messages"][1]
    assert sent == {"role": "assistant", "content": [THOUGHT, {"type": "text", "text": "moving"}, tool_use]}


def test_claude_streams_thinking_and_words_to_the_hook():
    route = AMock(ANTHROPIC_URL, _claude_reply([THOUGHT, {"type": "text", "text": "moving"}],
                                               stop_reason="end_turn"))
    model = make_model(_anthropic_cfg(), route.client)
    seen: list = []
    model.on_delta = lambda kind, text: seen.append((kind, text))
    model.complete([Message(role="user", text="go")], [])
    assert seen == [("reasoning", THOUGHT["thinking"]), ("text", "moving")]


def test_claude_input_tokens_include_the_cached_part():
    usage = {"input_tokens": 50, "output_tokens": 9, "cache_read_input_tokens": 9000,
             "cache_creation_input_tokens": 400}
    route = AMock(ANTHROPIC_URL, _claude_reply([{"type": "text", "text": "hi"}], usage, "end_turn"))
    out = make_model(_anthropic_cfg(), route.client).complete(_history(), [])
    assert out.usage == {"input": 9450, "output": 9}


def test_claude_opus_asks_for_a_fallback_model_on_a_declined_turn():
    route = AMock(ANTHROPIC_URL, _anthropic_ok())
    make_model(_anthropic_cfg(model="claude-opus-5-5"), route.client).complete(_history(), [])
    assert route.body()["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in route.requests[0].headers["anthropic-beta"]


def test_claude_declined_turn_says_so():
    reply = _claude_reply([], stop_reason="refusal")
    reply["stop_details"] = {"type": "refusal", "category": "cyber", "explanation": None}
    out = make_model(_anthropic_cfg(), AMock(ANTHROPIC_URL, reply).client).complete(_history(), [])
    assert "declined" in out.text and "cyber" in out.text and not out.tool_calls


def test_claude_turn_with_only_thinking_is_sent_back_with_a_placeholder():
    route = AMock(ANTHROPIC_URL, _claude_reply([THOUGHT], stop_reason="end_turn"))
    model = make_model(_anthropic_cfg(), route.client)
    out = model.complete([Message(role="user", text="go")], [])
    model.complete([Message(role="user", text="go"), out, Message(role="user", text="next")], [])
    sent = json.loads(route.requests[1].content)["messages"][1]["content"]
    assert sent == [THOUGHT, {"type": "text", "text": "(no text)"}]


def test_openai_api_sends_max_completion_tokens():
    route = Mock(OPENAI_URL, _openai_reply({"role": "assistant", "content": "hi"}))
    make_model(_openai_cfg(max_tokens=512), route.client).complete([Message(role="user", text="x")], [])
    body = route.body()
    assert body["max_completion_tokens"] == 512 and "max_tokens" not in body


def test_openai_api_empty_turn_is_not_retried_with_local_only_options():
    route = Mock(OPENAI_URL, _openai_reply({"role": "assistant", "content": ""}))
    make_model(_openai_cfg(), route.client).complete([Message(role="user", text="x")], [])
    assert len(route.requests) == 1
    assert "chat_template_kwargs" not in route.body()
