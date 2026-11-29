import json
from types import SimpleNamespace

import httpx2
import pytest
from openai_responses_stream import call, msg, reasoning, stream_response

from orah.config import BUILTIN_AGENTS, AgentCfg
from orah.models.base import ImagePart, Message, ModelError, make_model
from orah.models.openai_responses import OpenAIResponsesModel

TOOL = SimpleNamespace(name="add", description="add two numbers",
                       schema={"type": "object", "properties": {"a": {"type": "number"}}})


class Server:
    """Answers every request with the next scripted output; keeps the request bodies."""

    def __init__(self, *outputs, status=200):
        self.outputs, self.status, self.bodies = list(outputs), status, []

    def respond(self, request):
        self.bodies.append(json.loads(request.content))
        return stream_response(self.outputs.pop(0), status=self.status)

    def model(self, monkeypatch, **over):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
        cfg = AgentCfg(**{**BUILTIN_AGENTS["gpt"], **over})
        return make_model(cfg, httpx2.Client(transport=httpx2.MockTransport(self.respond)),
                          name="gpt")


def test_the_built_in_gpt_agent_uses_the_responses_api(monkeypatch):
    m = Server().model(monkeypatch)
    assert isinstance(m, OpenAIResponsesModel)
    assert m.cfg.model == "gpt-6.2-astra" and m.cfg.effort == "high"


def test_request_is_stateless_with_reasoning_kept_and_tools_not_strict(monkeypatch):
    srv = Server([msg("ok")])
    srv.model(monkeypatch, max_tokens=900).complete(
        [Message(role="system", text="be careful"), Message(role="user", text="go")], [TOOL])
    b = srv.bodies[0]
    assert b["store"] is False and b["include"] == ["reasoning.encrypted_content"]
    assert b["reasoning"] == {"summary": "auto", "effort": "high"}
    assert b["instructions"] == "be careful"
    assert b["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "go"}]}]
    assert b["tools"] == [{"type": "function", "name": "add", "description": "add two numbers",
                           "parameters": TOOL.schema, "strict": False}]
    assert b["max_output_tokens"] == 900


def test_reply_text_calls_reasoning_usage_and_live_deltas(monkeypatch):
    srv = Server([reasoning("plan the sum"), msg("adding"), call("add", {"a": 2})])
    m = srv.model(monkeypatch)
    seen = []
    m.on_delta = lambda kind, piece: seen.append((kind, piece))
    out = m.complete([Message(role="user", text="add")], [TOOL])
    assert out.text == "adding" and out.reasoning == "plan the sum"
    assert [(c.id, c.name, c.args) for c in out.tool_calls] == [("call_1", "add", {"a": 2})]
    assert out.usage == {"input": 10, "output": 5}
    assert seen == [("reasoning", "plan the sum"), ("text", "adding")]


def test_reasoning_is_replayed_unchanged_and_tool_images_follow_the_outputs(monkeypatch):
    srv = Server([reasoning("look first"), call("add", {"a": 1})], [msg("done")])
    m = srv.model(monkeypatch)
    ask = [Message(role="user", text="look")]
    first = m.complete(ask, [TOOL])
    result = Message(role="tool", text="seen", tool_call_id="call_1",
                     images=[ImagePart("wrist", b"\x89PNG")])
    m.complete([*ask, first, result], [TOOL])
    items = srv.bodies[1]["input"]
    assert [i.get("type") or i["role"] for i in items] == [
        "user", "reasoning", "function_call", "function_call_output", "user"]
    assert items[1]["encrypted_content"] == "ENC"  # the model's own reasoning goes back
    assert items[3] == {"type": "function_call_output", "call_id": "call_1",
                        "output": "seen\n(image attached in the next message)"}
    parts = items[4]["content"]
    assert parts[1] == {"type": "input_text", "text": "[wrist]"}
    assert parts[2]["type"] == "input_image" and parts[2]["image_url"].startswith("data:image/png")


def test_a_turn_without_replay_is_rebuilt_from_text_and_calls(monkeypatch):
    srv = Server([msg("ok")])
    from orah.models.base import ToolCall
    earlier = Message(role="assistant", text="calling", tool_calls=[ToolCall("c9", "add", {"a": 1})])
    srv.model(monkeypatch).complete(
        [Message(role="user", text="go"), earlier,
         Message(role="tool", text="1", tool_call_id="c9")], [TOOL])
    items = srv.bodies[0]["input"]
    assert items[1] == {"role": "assistant", "content": "calling"}
    assert items[2] == {"type": "function_call", "call_id": "c9", "name": "add",
                        "arguments": '{"a": 1}'}


def test_unparsable_arguments_are_kept_for_the_agent_to_see(monkeypatch):
    bad = dict(call("add", {}), arguments="{not json")
    out = Server([bad]).model(monkeypatch).complete([Message(role="user", text="x")], [TOOL])
    assert out.tool_calls[0].args == {"_invalid_arguments": "{not json"}


def test_a_400_names_the_agent_and_points_to_the_check(monkeypatch):
    srv = Server("function tools are not supported", status=400)
    with pytest.raises(ModelError, match="orah model check gpt"):
        srv.model(monkeypatch).complete([Message(role="user", text="x")], [TOOL])
