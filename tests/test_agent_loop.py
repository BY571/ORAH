import json

import numpy as np
import pytest
from conftest import ScriptedModel, say

from orah.agent.loop import AgentLoop
from orah.tools import Tool, ToolResult


def make_tool(name, calls, result=None):
    def handler(args):
        calls.append((name, args))
        return result(args) if callable(result) else (result or ToolResult(f"{name} ok"))

    return Tool(name, f"{name} tool", {"type": "object", "properties": {}}, handler)


def image_result(_args):
    return ToolResult("2 image(s)", [("wrist", np.zeros((480, 1280, 3), np.uint8)),
                                     ("overview", np.full((100, 50, 3), 7, np.uint8))])


def test_loop_returns_on_stop_tool_without_executing(tmp_path):
    calls = []
    tools = [make_tool("observe", calls), make_tool("finish", calls)]
    model = ScriptedModel([say("look", ("observe", {})),
                           say("done", ("finish", {"summary": "ok"}))])
    loop = AgentLoop(model, tools, tmp_path / "t.jsonl")
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "tool"
    assert out.tool_name == "finish"
    assert out.args == {"summary": "ok"}
    assert out.steps == 2
    assert calls == [("observe", {})]  # finish was returned, not executed


def test_loop_stops_at_max_steps(tmp_path):
    calls = []
    model = ScriptedModel([say("", ("observe", {})) for _ in range(5)])
    loop = AgentLoop(model, [make_tool("observe", calls)], tmp_path / "t.jsonl", max_steps=3)
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "max_steps"
    assert out.steps == 3
    assert len(model.calls) == 3
    assert len(calls) == 3


def test_loop_interrupted_by_should_stop(tmp_path):
    calls = []
    flag = {"stop": False}
    model = ScriptedModel([say("", ("observe", {})) for _ in range(5)],
                          on_call=lambda: flag.update(stop=True))
    loop = AgentLoop(model, [make_tool("observe", calls)], tmp_path / "t.jsonl",
                     should_stop=lambda: flag["stop"])
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "interrupted"
    assert len(model.calls) == 1


def test_image_trimming_keeps_newest_n(tmp_path):
    calls = []
    model = ScriptedModel([say("", ("observe", {})) for _ in range(3)]
                          + [say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", calls, image_result), make_tool("finish", calls)],
                     tmp_path / "t.jsonl", max_images_in_context=3)
    loop.add_user_message("go")
    loop.step_until({"finish"})
    sent, _ = model.calls[-1]  # 6 images taken by now, only the newest 3 sent
    imgs = [im for m in sent for im in m.images]
    assert [im.label for im in imgs] == ["overview @ step 2", "wrist @ step 3",
                                         "overview @ step 3"]
    text = "\n".join(m.text for m in sent)
    assert "[image wrist @ step 1 omitted, see " in text
    assert "[image overview @ step 1 omitted, see " in text
    assert "[image wrist @ step 2 omitted, see " in text
    assert "wrist @ step 3 omitted" not in text
    # observe frames are downscaled to 640 px on the long side, saved, and the full history kept
    import cv2

    w = cv2.imdecode(np.frombuffer(imgs[1].png, np.uint8), cv2.IMREAD_COLOR)
    assert w.shape[:2] == (240, 640)
    small = cv2.imdecode(np.frombuffer(imgs[2].png, np.uint8), cv2.IMREAD_COLOR)
    assert small.shape[:2] == (100, 50)  # never upscaled
    assert sum(len(m.images) for m in loop.messages) == 6


def test_transcript_written(tmp_path):
    calls = []
    model = ScriptedModel([say("let me look", ("observe", {})), say("", ("finish", {"summary": "s"}))])
    path = tmp_path / "run" / "transcript.jsonl"
    loop = AgentLoop(model, [make_tool("observe", calls, image_result)], path, system="SYS")
    loop.add_user_message("the task")
    loop.step_until({"finish"})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["role"] for r in rows] == ["system", "user", "assistant", "tool", "assistant"]
    assert rows[0]["text"] == "SYS"
    assert rows[1]["text"] == "the task"
    assert rows[2]["text"] == "let me look"
    assert rows[2]["tool_calls"][0]["name"] == "observe"
    tool_row = rows[3]
    assert tool_row["tool_call_id"] == rows[2]["tool_calls"][0]["id"]
    assert [i["label"] for i in tool_row["images"]] == ["wrist @ step 1", "overview @ step 1"]
    for img in tool_row["images"]:  # images as frame paths, not pixels
        assert (path.parent / img["path"]).is_file()
    assert "iVBOR" not in path.read_text()  # no base64 PNG in the transcript


def test_invalid_arguments_reach_tool(tmp_path):
    calls = []
    bad = {"_invalid_arguments": "{not json"}
    model = ScriptedModel([say("", ("observe", bad)), say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", calls)], tmp_path / "t.jsonl")
    loop.add_user_message("go")
    loop.step_until({"finish"})
    assert calls == [("observe", bad)]


def test_unknown_tool_and_no_tool_call_are_answered(tmp_path):
    model = ScriptedModel([say("", ("teleport", {})), say("just thinking"),
                           say("", ("finish", {}))])
    loop = AgentLoop(model, [], tmp_path / "t.jsonl")
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "tool"
    sent, _ = model.calls[1]
    assert sent[-1].role == "tool" and "unknown tool" in sent[-1].text
    sent, _ = model.calls[2]
    assert sent[-1].role == "user" and "call a tool" in sent[-1].text


def test_pending_stop_tool_is_answered_before_next_turn(tmp_path):
    calls = []
    model = ScriptedModel([say("", ("request_inference", {"plan": "p"})),
                           say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", calls)], tmp_path / "t.jsonl")
    loop.add_user_message("go")
    first = loop.step_until({"request_inference", "finish"})
    loop.answer(first, "operator rejected: move slower")
    loop.step_until({"finish"})
    sent, _ = model.calls[1]
    assert sent[-1].role == "tool"
    req_id = next(m for m in loop.messages if m.tool_calls).tool_calls[0].id
    assert sent[-1].tool_call_id == req_id
    assert sent[-1].text == "operator rejected: move slower"


def test_halted_move_returns_halted(tmp_path):
    calls = []
    model = ScriptedModel([say("", ("move_to", {}), ("observe", {}))])
    tools = [make_tool("move_to", calls, ToolResult("move stopped: operator. The arm halted")),
             make_tool("observe", calls)]
    loop = AgentLoop(model, tools, tmp_path / "t.jsonl")
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "halted"
    assert out.tool_name == "move_to"
    assert "stopped" in out.args["reason"]
    assert calls == [("move_to", {})]  # the rest of that turn is not executed
    assert loop.messages[-1].role == "tool" and "not executed" in loop.messages[-1].text


MOVE_ERROR = ToolResult("move error: arm backend error during the move: OSError: io")


def _move_tools(calls, results):
    seq = iter(results)
    return [make_tool("move_to", calls, lambda _a: next(seq)), make_tool("robot_state", calls),
            make_tool("observe", calls)]


def test_two_consecutive_move_errors_halt_for_the_operator(tmp_path):
    calls = []
    # robot_state in between (as the error text advises) does not reset the count
    model = ScriptedModel([say("", ("move_to", {})), say("", ("robot_state", {})),
                           say("", ("move_to", {}), ("observe", {}))])
    loop = AgentLoop(model, _move_tools(calls, [MOVE_ERROR, MOVE_ERROR]), tmp_path / "t.jsonl")
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "halted"
    assert "2 moves in a row" in out.args["reason"]
    assert calls == [("move_to", {}), ("robot_state", {}), ("move_to", {})]


def test_a_single_move_error_does_not_halt(tmp_path):
    calls = []
    model = ScriptedModel([say("", ("move_to", {})), say("", ("move_to", {})),
                           say("", ("move_to", {})), say("", ("finish", {}))])
    results = [MOVE_ERROR, ToolResult("move done"), MOVE_ERROR]
    loop = AgentLoop(model, _move_tools(calls, results), tmp_path / "t.jsonl")
    loop.add_user_message("go")
    assert loop.step_until({"finish"}).kind == "tool"
    assert len(calls) == 3


def test_move_error_count_restarts_after_a_halt(tmp_path):
    calls = []
    model = ScriptedModel([say("", ("move_to", {})), say("", ("move_to", {})),
                           say("", ("move_to", {})), say("", ("finish", {}))])
    loop = AgentLoop(model, _move_tools(calls, [MOVE_ERROR] * 3), tmp_path / "t.jsonl")
    loop.add_user_message("go")
    assert loop.step_until({"finish"}).kind == "halted"
    loop.add_user_message("resumed")
    assert loop.step_until({"finish"}).kind == "tool"  # one error after the operator's resume


def test_loop_events(tmp_path):
    events = []
    calls = []
    model = ScriptedModel([say("hello", ("observe", {"code": "x" * 50_000})),
                           say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", calls, image_result)], tmp_path / "t.jsonl",
                     on_event=lambda kind, data: events.append((kind, data)))
    loop.add_user_message("go")
    loop.step_until({"finish"})
    assert events[0][0] == "prompt"  # the user prompt opens the conversation
    assert [k for k, _ in events].count("model_wait") == 2  # one per model turn
    events = [e for e in events[1:] if e[0] != "model_wait"]
    kinds = [k for k, _ in events]
    assert kinds == ["assistant_text", "tool_call", "tool_result", "tool_call"]
    assert events[3][1]["name"] == "finish"  # the stop tool is shown, then returned
    assert events[0][1]["text"] == "hello"
    assert events[1][1]["name"] == "observe"
    assert len(events[1][1]["args"]["code"]) < 41_000  # display cap (LIVE_CAP), transcript keeps all
    assert len(events[2][1]["images"]) == 2


def test_assistant_text_event_truncated(tmp_path):
    events = []
    model = ScriptedModel([say("y" * 50_000, ("finish", {}))])
    loop = AgentLoop(model, [], tmp_path / "t.jsonl", on_event=lambda k, d: events.append((k, d)))
    loop.add_user_message("go")
    loop.step_until({"finish"})
    said = next(d for k, d in events if k == "assistant_text")
    assert 40_000 <= len(said["text"]) < 40_100
    assert loop.messages[-1].text == "y" * 50_000  # the transcript keeps the full text


def test_long_tool_result_is_capped_in_context_but_kept_in_transcript(tmp_path):
    big = "HEAD-" + "x" * 50_000 + "-TAIL"
    calls = []
    model = ScriptedModel([say("", ("run_python", {})), say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("run_python", calls, ToolResult(big))],
                     tmp_path / "transcript.jsonl")
    loop.add_user_message("go")
    loop.step_until({"finish"})
    sent = next(m for m in model.calls[1][0] if m.role == "tool").text
    body, status = sent.rsplit("\n[", 1)  # the turn's budget line follows the last result
    assert status == "turns left in this phase: 39]"
    assert len(sent) <= 8_200
    assert body.startswith("HEAD-") and body.endswith("-TAIL")
    assert "transcript.jsonl" in sent and "omitted" in sent
    rows = [json.loads(line) for line in (tmp_path / "transcript.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows if r["role"] == "tool"] == [big + "\n[" + status]


def test_reasoning_goes_to_the_transcript_but_not_back_to_the_model(tmp_path):
    calls = []
    first = say("look", ("observe", {}))
    first.reasoning = "private thoughts"
    model = ScriptedModel([first, say("", ("finish", {"summary": "s"}))])
    path = tmp_path / "t.jsonl"
    loop = AgentLoop(model, [make_tool("observe", calls)], path)
    loop.add_user_message("go")
    loop.step_until({"finish"})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[1]["reasoning"] == "private thoughts"
    assert "reasoning" not in rows[0]  # only turns that have reasoning carry the field
    sent = model.calls[1][0]
    assert all(not m.reasoning for m in sent)


def _failing(exc):
    def item(_messages, _tools):
        raise exc
    return item


def _model_errors():
    import httpx2
    import openai

    from orah.models import ModelError

    req = httpx2.Request("POST", "http://spark:8888/v1/chat/completions")
    return [ModelError("the server rejected tool calls"), openai.APITimeoutError(request=req),
            openai.APIConnectionError(request=req),
            openai.InternalServerError("boom", response=httpx2.Response(500, request=req),
                                       body=None)]


@pytest.mark.parametrize("exc", _model_errors(), ids=lambda e: type(e).__name__)
def test_a_model_error_halts_for_the_operator_and_the_loop_can_go_on(tmp_path, exc):
    calls = []
    model = ScriptedModel([_failing(exc), say("", ("finish", {"summary": "s"}))])
    loop = AgentLoop(model, [make_tool("observe", calls)], tmp_path / "t.jsonl")
    loop.add_user_message("go")
    out = loop.step_until({"finish"})
    assert out.kind == "halted" and out.steps == 0
    assert out.args["reason"].startswith("model error: ")
    assert type(exc).__name__ in out.args["reason"]
    loop.add_user_message("carry on")
    out = loop.step_until({"finish"})
    assert out.kind == "tool" and out.tool_name == "finish"
    assert [m.role for m in model.calls[1][0]] == ["user", "user"]


def test_a_bug_in_the_model_code_is_not_swallowed(tmp_path):
    model = ScriptedModel([_failing(KeyError("oops"))])
    loop = AgentLoop(model, [], tmp_path / "t.jsonl")
    loop.add_user_message("go")
    with pytest.raises(KeyError):
        loop.step_until({"finish"})


def test_model_thinking_is_emitted_for_the_dashboard(tmp_path):
    from orah.models import Message

    events: list = []
    think = Message(role="assistant", text="", reasoning="Let me find the green cube first.",
                    tool_calls=say("", ("finish", {"summary": "x"})).tool_calls)
    loop = AgentLoop(ScriptedModel([think]), [make_tool("finish", [])], tmp_path / "t.jsonl",
                     on_event=lambda k, d: events.append((k, d)))
    loop.add_user_message("go")
    loop.step_until({"finish"})
    assert ("thinking", {"text": "Let me find the green cube first."}) in events


def test_system_and_user_prompts_are_emitted(tmp_path):
    events: list = []
    AgentLoop(ScriptedModel([]), [], tmp_path / "t.jsonl", system="be careful",
              on_event=lambda k, d: events.append((k, d))).add_user_message("pick the cube")
    assert ("prompt", {"role": "system", "text": "be careful"}) in events
    assert ("prompt", {"role": "user", "text": "pick the cube"}) in events


def test_long_thinking_reaches_the_dashboard_whole(tmp_path):
    """Regression: only the last 2000 characters of the reasoning were shown."""
    from orah.models import Message

    events: list = []
    long = "start " + "x" * 5000 + " end"
    think = Message(role="assistant", text="", reasoning=long,
                    tool_calls=say("", ("finish", {"summary": "x"})).tool_calls)
    loop = AgentLoop(ScriptedModel([think]), [make_tool("finish", [])], tmp_path / "t.jsonl",
                     on_event=lambda k, d: events.append((k, d)))
    loop.add_user_message("go")
    loop.step_until({"finish"})
    assert ("thinking", {"text": long}) in events


def test_live_deltas_are_emitted_while_the_model_writes(tmp_path, monkeypatch):
    import orah.agent.loop as loop_mod

    monkeypatch.setattr(loop_mod, "LIVE_EVERY_S", 0.0)
    events: list = []
    final = say("", ("finish", {"summary": "x"}))

    class Streaming(ScriptedModel):
        on_delta = None

        def complete(self, messages, tools):
            self.on_delta("reasoning", "thinking about ")
            self.on_delta("reasoning", "the cube")
            return super().complete(messages, tools)

    loop = AgentLoop(Streaming([final]), [make_tool("finish", [])], tmp_path / "t.jsonl",
                     on_event=lambda k, d: events.append((k, d)))
    loop.add_user_message("go")
    loop.step_until({"finish"})
    live = [d["text"] for k, d in events if k == "live_delta"]
    assert "".join(live) == "thinking about the cube"


def test_operator_message_reaches_the_model_at_the_next_turn(tmp_path):
    events: list = []
    inbox = [["look left first"]]
    model = ScriptedModel([say("", ("observe", {})), say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", []), make_tool("finish", [])],
                     tmp_path / "t.jsonl", on_event=lambda k, d: events.append((k, d)),
                     inbox=lambda: inbox.pop() if inbox else [])
    loop.add_user_message("go")
    loop.step_until({"finish"})
    users = [m.text for m in loop.messages if m.role == "user"]
    assert users == ["go", "[message from the operator] look left first"]
    # it sits after the user prompt and before the first model turn's reply
    assert loop.messages[2].role == "assistant"
    assert ("prompt", {"role": "operator", "text": "look left first"}) in events


def test_budget_line_follows_only_the_last_result_of_a_turn(tmp_path):
    model = ScriptedModel([say("", ("observe", {}), ("observe", {})), say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", []), make_tool("finish", [])],
                     tmp_path / "t.jsonl", max_steps=10,
                     status=lambda: "tokens used this run: 1,500 of 10,000 (15%)")
    loop.add_user_message("go")
    loop.step_until({"finish"})
    tools = [m.text for m in loop.messages if m.role == "tool"]
    assert "turns left" not in tools[0]
    assert tools[1].endswith("\n[turns left in this phase: 9; tokens used this run: 1,500 of "
                             "10,000 (15%)]")


def test_budget_line_leaves_out_turns_when_there_is_no_turn_limit(tmp_path):
    from orah.agent.loop import NO_TURN_LIMIT

    model = ScriptedModel([say("", ("observe", {})), say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", []), make_tool("finish", [])],
                     tmp_path / "t.jsonl", max_steps=NO_TURN_LIMIT, status=lambda: "tokens 5")
    loop.add_user_message("go")
    loop.step_until({"finish"})
    assert next(m.text for m in loop.messages if m.role == "tool").endswith("\n[tokens 5]")


def test_old_images_are_dropped_in_steps_so_the_context_start_stays_the_same(tmp_path):
    """Two images per look and a limit of 12: images 13 and 14 drop the oldest six at once,
    and the next two looks only add to the end (a provider's prompt cache keeps working)."""
    calls = []
    model = ScriptedModel([say("", ("observe", {})) for _ in range(9)] + [say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", calls, image_result), make_tool("finish", calls)],
                     tmp_path / "t.jsonl", max_images_in_context=12)
    loop.add_user_message("go")
    loop.step_until({"finish"})
    sent = [msgs for msgs, _ in model.calls]
    counts = [sum(len(m.images) for m in msgs) for msgs in sent]
    assert counts == [0, 2, 4, 6, 8, 10, 12, 8, 10, 12]
    changed = [i for i in range(1, len(sent)) if sent[i][:len(sent[i - 1])] != sent[i - 1]]
    assert changed == [7]  # only the turn that dropped six images rewrote the start


def test_provider_replay_is_kept_on_assistant_turns(tmp_path):
    from orah.models import Message, ToolCall

    first = Message(role="assistant", tool_calls=[ToolCall("c1", "observe", {})],
                    reasoning="look first", replay=[{"type": "thinking", "thinking": "look first",
                                                     "signature": "s"}])
    model = ScriptedModel([first, say("", ("finish", {}))])
    loop = AgentLoop(model, [make_tool("observe", []), make_tool("finish", [])], tmp_path / "t.jsonl")
    loop.add_user_message("go")
    loop.step_until({"finish"})
    turn = next(m for m in model.calls[1][0] if m.role == "assistant")
    assert turn.replay == first.replay and turn.reasoning is None
    assert "signature" not in (tmp_path / "t.jsonl").read_text()  # never logged
