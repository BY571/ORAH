import json
import zlib

import httpx2
import pytest
import yaml
from anthropic_stream import stream_response
from conftest import daemon_config
from typer.testing import CliRunner

from orah import model_check
from orah.cli import app
from orah.config import AgentCfg

ENDPOINT = "http://spark:8888/v1"


def _reply(message):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}


class FakeOpenAI:
    """A tiny OpenAI compatible server: GET /models and POST /chat/completions."""

    def __init__(self, models=("m",), tools=True, vision=True, color="red", args=None, down=False,
                 final="The sum is 5.", tool_vision=True):
        self.final = final
        self.tool_vision = tool_vision  # False: rejects images in tool messages, as OpenAI does
        self.models, self.tools, self.vision, self.color = models, tools, vision, color
        self.args = args if args is not None else {"a": 2, "b": 3}
        self.down = down
        self.bodies: list[dict] = []

    def respond(self, request):
        if self.down:
            raise httpx2.ConnectError("connection refused")
        if request.url.path.endswith("/models"):
            data = [{"id": i, "object": "model", "created": 0, "owned_by": "me"} for i in self.models]
            return httpx2.Response(200, json={"object": "list", "data": data})
        body = json.loads(request.content)
        self.bodies.append(body)
        msgs = body["messages"]
        if body.get("tools") and not self.tools:
            return httpx2.Response(400, json={"error": {"message": '"auto" tool choice requires '
                                                        "--enable-auto-tool-choice"}})
        images = [p for m in msgs if isinstance(m.get("content"), list)
                  for p in m["content"] if p.get("type") == "image_url"]
        if not self.tool_vision and any(m["role"] == "tool" and isinstance(m["content"], list)
                                        for m in msgs):
            return httpx2.Response(400, json={"error": {"message": "Image URLs are only allowed "
                                                        "for messages with role 'user'"}})
        if images:
            if not self.vision:
                return httpx2.Response(400, json={"error": {"message": "image input not supported"}})
            return httpx2.Response(200, json=_reply({"role": "assistant", "content": f"{self.color}."}))
        if msgs[-1]["role"] == "tool":
            return httpx2.Response(200, json=_reply({"role": "assistant", "content": self.final}))
        if body.get("tools"):
            name = body["tools"][0]["function"]["name"]
            call = {"id": "c1", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(self.args if name == "add" else {})}}
            return httpx2.Response(200, json=_reply({"role": "assistant", "content": None,
                                                     "tool_calls": [call]}))
        return httpx2.Response(200, json=_reply({"role": "assistant", "content": "pong"}))

    @property
    def client(self):
        return httpx2.Client(transport=httpx2.MockTransport(self.respond))


def _local(**kw):
    d = {"kind": "local", "provider": "openai_compat", "model": "m", "endpoint": ENDPOINT}
    d.update(kw)
    return AgentCfg(**d)


def _run(server, cfg=None):
    return {r.name: r for r in model_check.run_checks("qwen", cfg or _local(), http_client=server.client)}


def test_all_checks_pass_against_a_capable_server():
    server = FakeOpenAI()
    results = _run(server)
    assert list(results) == ["models", "chat", "tools", "image", "tool image"]
    assert all(r.ok for r in results.values()), results
    assert all(r.latency_s is not None and r.latency_s >= 0 for r in results.values())
    # the tool round trip sent the tool result back
    assert any(m["role"] == "tool" and "5" in m["content"] for b in server.bodies for m in b["messages"])


def test_model_not_listed_names_the_ids_the_server_has():
    r = _run(FakeOpenAI(models=("other-a", "other-b")))["models"]
    assert not r.ok and "other-a" in r.detail and "other-b" in r.detail


def test_unreachable_server_fails_and_skips_the_rest():
    results = _run(FakeOpenAI(down=True))
    assert not results["models"].ok
    assert all(not results[n].ok and "not run" in results[n].detail
               for n in ("chat", "tools", "image", "tool image"))


def test_server_without_tool_calls_fails_the_tools_line():
    results = _run(FakeOpenAI(tools=False))
    assert results["chat"].ok and results["image"].ok
    assert not results["tools"].ok and "tool" in results["tools"].detail


def test_wrong_tool_arguments_fail():
    r = _run(FakeOpenAI(args={"a": 2, "b": 4}))["tools"]
    assert not r.ok and "4" in r.detail


def test_tool_result_must_be_used_in_the_answer():
    r = _run(FakeOpenAI(final="I could not tell."))["tools"]
    assert not r.ok and "not used" in r.detail


def test_image_check_needs_the_word_red():
    assert not _run(FakeOpenAI(color="blue"))["image"].ok
    assert not _run(FakeOpenAI(vision=False))["image"].ok


def test_tool_image_check_sends_the_picture_inside_the_tool_message_for_local_agents():
    server = FakeOpenAI()
    assert _run(server)["tool image"].ok
    last = server.bodies[-1]["messages"]
    assert [m["role"] for m in last] == ["user", "assistant", "tool"]
    assert [p["type"] for p in last[-1]["content"]] == ["text", "text", "image_url"]


def test_tool_image_check_fails_on_a_server_that_rejects_images_in_tool_messages():
    result = _run(FakeOpenAI(tool_vision=False))["tool image"]
    assert not result.ok and "only allowed" in result.detail
    # the user_message layout is the fallback for such servers
    assert _run(FakeOpenAI(tool_vision=False), _local(tool_images="user_message"))["tool image"].ok


def test_tool_image_check_needs_a_look_call_and_the_word_red():
    assert not _run(FakeOpenAI(tools=False))["tool image"].ok
    assert not _run(FakeOpenAI(color="blue"))["tool image"].ok


def test_red_square_png_is_a_real_png_red_on_white():
    png = model_check.red_square_png(size=8, square=4)
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    idat = png[png.index(b"IDAT") + 4: png.index(b"IEND") - 8]
    raw = zlib.decompress(idat)
    rows = [raw[i * 25 + 1:(i + 1) * 25] for i in range(8)]  # filter byte + 8 RGB pixels
    assert rows[0][:3] == b"\xff\xff\xff"  # corner is white
    assert rows[4][4 * 3:4 * 3 + 3] == b"\xff\x00\x00"  # centre is red


def test_format_prints_one_line_per_check_with_latency():
    out = model_check.format_results(_run(FakeOpenAI(color="blue")).values())
    lines = out.splitlines()
    assert len(lines) == 5
    assert lines[0].startswith("ok") and " ms" in lines[0]
    assert lines[3].startswith("FAIL") and lines[4].startswith("FAIL  tool image")


def _write_cfg(tmp_path, agents, default):
    base = daemon_config().model_dump(mode="json")
    base["agents"], base["default_agent"] = agents, default
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(base))
    return path


LOCAL = {"kind": "local", "provider": "openai_compat", "model": "m", "endpoint": ENDPOINT}


@pytest.mark.parametrize("server, code", [(FakeOpenAI(), 0), (FakeOpenAI(color="blue"), 1)])
def test_cli_model_check_exit_code_and_default_agent(tmp_path, monkeypatch, server, code):
    monkeypatch.setattr(model_check, "default_http_client", lambda: server.client)
    path = _write_cfg(tmp_path, {"local": LOCAL}, "local")
    res = CliRunner().invoke(app, ["model", "check", "--config", str(path)])
    assert res.exit_code == code, res.output
    assert "agent local" in res.output and "image" in res.output


def test_cli_model_check_unknown_agent(tmp_path):
    path = _write_cfg(tmp_path, {"local": LOCAL}, "local")
    res = CliRunner().invoke(app, ["model", "check", "nope", "--config", str(path)])
    assert res.exit_code == 2 and "local" in res.output


class FakeAnthropic:
    def respond(self, request):
        if request.url.path == "/v1/models":
            return httpx2.Response(200, json={"data": [{"id": "claude-x", "type": "model",
                                                        "display_name": "x", "created_at": "2026-01-01T00:00:00Z"}],
                                              "has_more": False, "first_id": "claude-x", "last_id": "claude-x"})
        body = json.loads(request.content)
        last = body["messages"][-1]["content"]
        kinds = [b["type"] for b in last] if isinstance(last, list) else []
        kinds += [c["type"] for b in last if isinstance(last, list) and b["type"] == "tool_result"
                  and isinstance(b.get("content"), list) for c in b["content"]]
        if "image" in kinds:
            content = [{"type": "text", "text": "Red"}]
        elif "tool_result" in kinds:
            content = [{"type": "text", "text": "5"}]
        elif body.get("tools"):
            name = body["tools"][0]["name"]
            content = [{"type": "tool_use", "id": "t1", "name": name,
                        "input": {"a": 2, "b": 3} if name == "add" else {}}]
        else:
            content = [{"type": "text", "text": "pong"}]
        return stream_response({"id": "m", "type": "message", "role": "assistant",
                                "model": "claude-x", "content": content, "stop_reason": "end_turn",
                                "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}})


def test_api_agents_are_checked_too(monkeypatch):
    monkeypatch.setenv("K", "sk")
    cfg = AgentCfg(kind="api", provider="anthropic", model="claude-x", key_env="K")
    client = httpx2.Client(transport=httpx2.MockTransport(FakeAnthropic().respond))
    results = model_check.run_checks("claude", cfg, http_client=client)
    assert all(r.ok for r in results), results


def test_missing_key_is_one_failed_line(monkeypatch):
    monkeypatch.delenv("K", raising=False)
    cfg = AgentCfg(kind="api", provider="anthropic", model="claude-x", key_env="K")
    results = model_check.run_checks("claude", cfg)
    assert len(results) == 1 and not results[0].ok and "K" in results[0].detail


@pytest.mark.parametrize("args", [{"a": "2", "b": "3"}, {"a": 2.0, "b": " 3 "}, {"a": "2", "b": 3}])
def test_tool_arguments_as_strings_or_floats_pass(args):
    assert _run(FakeOpenAI(args=args))["tools"].ok


@pytest.mark.parametrize("args", [{"a": "two", "b": 3}, {"a": True, "b": 3}, {"a": 2}])
def test_tool_arguments_that_are_not_the_numbers_fail(args):
    assert not _run(FakeOpenAI(args=args))["tools"].ok


def test_a_slow_check_prints_a_thinking_hint():
    fast = [model_check.Result("chat", True, "replied 'pong'", 59.0)]
    assert "thinking_budget" not in model_check.format_results(fast)
    slow = fast + [model_check.Result("tools", True, "ok", 61.0)]
    out = model_check.format_results(slow)
    assert "tools" in out.splitlines()[-1] and "thinking_budget" in out and "max_tokens" in out


def test_cli_model_list_shows_the_built_in_models_and_their_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    path = _write_cfg(tmp_path, {"local": LOCAL}, "local")
    res = CliRunner().invoke(app, ["model", "list", "--config", str(path)])
    assert res.exit_code == 0, res.output
    lines = {line.split()[1] if line.startswith("*") else line.split()[0]: line
             for line in res.output.splitlines() if line.strip()}
    assert lines["local"].startswith("*") and "ANTHROPIC_API_KEY set" in lines["claude"]
    assert "no key: add OPENAI_API_KEY to .env" in lines["gpt"]


def test_cli_model_use_changes_only_the_default_line(tmp_path):
    path = _write_cfg(tmp_path, {"local": LOCAL}, "local")
    path.write_text("# my setup\n" + path.read_text())
    res = CliRunner().invoke(app, ["model", "use", "claude", "--config", str(path)])
    assert res.exit_code == 0, res.output
    text = path.read_text()
    assert text.startswith("# my setup\n") and "default_agent: claude\n" in text
    assert "default_agent: local" not in text
    res = CliRunner().invoke(app, ["model", "use", "nope", "--config", str(path)])
    assert res.exit_code == 2 and "default_agent: claude" in path.read_text()
