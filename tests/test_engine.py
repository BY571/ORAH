import json

import numpy as np
import pytest
from conftest import ScriptedModel, daemon_config, say

from orah.agent import engine as engine_mod
from orah.agent.engine import RunEngine
from orah.agent.tasks import PRESETS, resolve_task
from orah.library import Library
from orah.models import Message
from orah.motion import MoveResult
from orah.session import ExecResult
from orah.tools import ToolContext, build_tools

TASK = "place the green cube in the grey bin"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FakeRobot:
    def __init__(self, log=None):
        self.run_id = None
        self.latched = False
        self.started = []
        self.ended = []
        self.stops = 0
        self.move_result = MoveResult("done", "", {})
        self.log = log if log is not None else []

    def start_run(self, task, agent=None):
        self.started.append((task, agent))
        self.run_id = "run-1"
        return "run-1"

    def end_run(self, verdict):
        self.log.append("end_run")
        self.ended.append(verdict)
        self.run_id = None

    def stop(self):
        self.log.append("stop")
        self.stops += 1
        self.latched = True

    def state(self):
        return {"joints": {"gripper": 0.0}, "ee_pose": {"xyz": [0.2, 0.0, 0.1], "rpy": None},
                "moving": False, "torque": True, "stop_latched": self.latched,
                "stop_reason": "operator" if self.latched else None}

    def move_to(self, *a, **kw):
        return self.move_result


class FakeCams:
    run_id = None

    def names(self):
        return ["wrist"]

    def grab(self, name):
        return np.zeros((48, 64, 3), np.uint8)


class FakeSession:
    def __init__(self, log):
        self.log = log
        self.codes = []
        self.timeout_s = 60.0
        self.shut = False

    def start(self):
        self.log.append("start")

    def set_run_id(self, run_id):
        self.log.append(f"set_run_id {run_id}")

    def restart(self):
        self.log.append("restart")

    def run(self, code, timeout_s=None):
        self.codes.append(code)
        if "boom" in code:
            return ExecResult("", "NameError: name 'boom' is not defined")
        return ExecResult("ok\n", None)

    def shutdown(self):
        self.shut = True
        self.log.append("shutdown")

    def interrupt(self):
        self.log.append("interrupt")


class Gate:
    """Scripted operator: answers in order; every wait advances the clock by 100 s."""

    def __init__(self, clock, accept=(), verdicts=(), operator=(), robot=None):
        self.clock = clock
        self.accept = list(accept)
        self.verdicts = list(verdicts)
        self.operator = list(operator)
        self.robot = robot
        self.plans = []
        self.judged = []
        self.reasons = []

    def wait_acceptance(self, plan):
        self.plans.append(plan)
        self.clock.t += 100
        return self.accept.pop(0)

    def judge(self, task, attempt):
        self.judged.append((task, attempt))
        self.clock.t += 100
        return self.verdicts.pop(0)

    def wait_operator(self, reason):
        self.reasons.append(reason)
        self.clock.t += 100
        answer = self.operator.pop(0)
        if answer == "continue" and self.robot is not None:
            self.robot.latched = False  # the operator ran `orah resume`
        return answer


@pytest.fixture
def env(tmp_path):
    log = []
    clock = Clock()
    cfg = daemon_config()
    lib = Library(tmp_path / "lib")
    lib.save_skill("pick_place", "def pick_place():\n    pass\n",
                   "pick the green cube and place it in the grey bin", ["cube", "bin"], None)
    robot = FakeRobot(log)
    session = FakeSession(log)
    events = []

    def build(script, gate_kw, judge_mode="human", critic=None, robot_=None, **kw):
        r = robot_ or robot
        model = ScriptedModel(script, on_call=lambda: (setattr(clock, "t", clock.t + 1),
                                                       log.append("model")))
        gate = Gate(clock, robot=r, **gate_kw)
        cams = FakeCams()

        def tools_factory(run_id):
            return build_tools(ToolContext(r, cams, session, lib, cfg, run_id))

        eng = RunEngine(cfg, model, critic, tools_factory, session, r, cams, lib, gate,
                        judge_mode, events.append, runs_dir=tmp_path / "runs", clock=clock,
                        post_event=lambda kind, payload: None, **kw)
        return eng, model, gate

    class Env:
        pass

    e = Env()
    e.__dict__.update(build=build, log=log, clock=clock, cfg=cfg, lib=lib, robot=robot,
                      session=session, events=events, tmp_path=tmp_path)
    return e


def flow(events):
    return [e.data["phase"] if e.kind == "phase" else e.kind for e in events
            if e.kind in ("phase", "inference_requested", "verdict")]


SOLVED = {"solved": True, "note": "in the bin", "judge": "human"}
FAILED = {"solved": False, "note": "cube missed the bin", "judge": "human"}
USE_SKILL = {"code": "from orah_lib import pick_place\npick_place()"}


def test_engine_explore_request_accept_inference_solved(env):
    eng, _model, gate = env.build(
        [say("look", ("observe", {})),
         say("ready", ("request_inference", {"plan": "call pick_place"})),
         say("", ("run_python", USE_SKILL)),
         say("", ("finish", {"summary": "placed"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]})
    res = eng.run(TASK)
    assert flow(env.events) == ["explore", "inference_requested", "awaiting_acceptance",
                                "inference", "judging", "verdict", "done"]
    assert res.solved is True
    assert res.run_id == "run-1"
    assert res.explore_s == pytest.approx(2.0)  # two model turns; the 100 s gate wait excluded
    assert res.first_request_s == pytest.approx(2.0)
    assert len(res.attempts) == 1
    assert res.attempts[0].inference_s == pytest.approx(2.0)  # judging excluded
    assert res.attempts[0].verdict["solved"] is True
    assert gate.plans == ["call pick_place"]
    assert env.robot.started == [(TASK, "a")]
    assert res.folder == env.tmp_path / "runs" / "run-1"
    assert (res.folder / "transcript.jsonl").is_file()
    ev = next(e for e in env.events if e.kind == "inference_requested")
    assert ev.data["plan"] == "call pick_place" and ev.phase == "explore"
    timers = [e for e in env.events if e.kind == "timer"]
    assert timers[-1].data["explore_s"] == pytest.approx(2.0)
    assert timers[-1].data["inference_s"] == pytest.approx(2.0)


def test_engine_reject_note_returns_to_explore(env):
    eng, model, gate = env.build(
        [say("", ("request_inference", {"plan": "p1"})),
         say("", ("request_inference", {"plan": "p2"})),
         say("", ("finish", {"summary": "done"}))],
        {"accept": [("reject", "reset the cube first, move slower"), ("accept", None)],
             "verdicts": [SOLVED]})
    res = eng.run(TASK)
    sent, tools = model.calls[1]  # second explore turn
    assert "request_inference" in tools
    assert sent[-1].role == "tool"
    assert "reset the cube first, move slower" in sent[-1].text
    assert gate.plans == ["p1", "p2"]
    assert res.solved is True and len(res.attempts) == 1


def test_engine_failed_attempt_returns_to_explore_with_reasons(env):
    eng, model, _gate = env.build(
        [say("EXPLORE-1", ("request_inference", {"plan": "p1"})),
         say("", ("finish", {"summary": "tried"})),
         say("", ("request_inference", {"plan": "p2"}))],
        {"accept": [("accept", None), ("end", None)], "verdicts": [FAILED]})
    res = eng.run(TASK)
    sent, _tools = model.calls[2]  # back in the explore conversation
    assert any(m.text == "EXPLORE-1" for m in sent)
    tail = "\n".join(m.text for m in sent[-2:])
    assert "cube missed the bin" in tail
    assert "restarted" in tail  # the kernel was restarted for the attempt
    assert "finish: tried" in tail  # how the attempt ended
    assert "transcript-attempt-1.jsonl" in tail
    assert res.solved is False
    assert [a.verdict["solved"] for a in res.attempts] == [False]
    assert flow(env.events)[-1] == "done"
    final = env.robot.ended[-1]
    assert final["solved"] is False
    assert "ended by the operator" in final["note"]


def test_inference_context_is_fresh(env):
    eng, model, _gate = env.build(
        [say("EXPLORE-SECRET", ("observe", {})),
         say("", ("request_inference", {"plan": "THE-PLAN"})),
         say("", ("finish", {"summary": "x"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]})
    eng.run(TASK)
    sent, _ = model.calls[2]
    assert [m.role for m in sent] == ["system", "user"]
    blob = "\n".join(m.text for m in sent)
    assert "EXPLORE-SECRET" not in blob
    assert not any(m.images for m in sent)
    assert "THE-PLAN" in sent[0].text
    assert "pick_place" in sent[0].text  # library hit
    assert TASK in sent[1].text


def test_kernel_restarted_before_inference(env):
    eng, _model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})),
         say("", ("finish", {"summary": "x"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]})
    eng.run(TASK)
    assert env.log[:3] == ["set_run_id run-1", "model", "restart"]
    assert env.log[3] == "model"


def test_request_inference_absent_in_inference(env):
    eng, model, gate = env.build(
        [say("", ("request_inference", {"plan": "p"})),
         say("", ("request_inference", {"plan": "again"})),
         say("", ("finish", {"summary": "x"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]})
    eng.run(TASK)
    assert "request_inference" in model.calls[0][1]
    assert "request_inference" not in model.calls[1][1]
    assert "finish" in model.calls[1][1]
    assert "unknown tool" in model.calls[2][0][-1].text  # not available, answered as such
    assert gate.plans == ["p"]


def test_stop_tool_pauses_for_operator(env):
    eng, model, gate = env.build(
        [say("", ("stop", {})),
         say("", ("request_inference", {"plan": "p"}))],
        {"operator": ["continue"], "accept": [("end", None)]})
    res = eng.run(TASK)
    assert env.robot.stops == 1
    assert len(gate.reasons) == 1
    assert "stop" in gate.reasons[0]
    assert "error" in [e.kind for e in env.events]
    assert "paused" in flow(env.events)
    sent, _ = model.calls[1]
    assert sent[-1].role == "user" and "operator resumed" in sent[-1].text
    assert res.explore_s == pytest.approx(2.0)  # the operator wait is excluded


def test_stopped_move_pauses_and_end_ends_run(env):
    env.robot.move_result = MoveResult("watchdog", "no heartbeat", {})
    eng, model, gate = env.build(
        [say("", ("move_to", {"x": 0.2, "y": 0, "z": 0.1})),
         say("never sent", ("observe", {}))],
        {"operator": ["end"]})
    res = eng.run(TASK)
    assert len(model.calls) == 1
    assert "watchdog" in gate.reasons[0]
    assert res.solved is False
    assert env.robot.ended and env.robot.ended[-1]["solved"] is False


def test_two_move_errors_in_a_row_pause_for_the_operator(env):
    env.robot.move_result = MoveResult("error", "arm backend error during the move: OSError", {})
    move = ("move_to", {"x": 0.2, "y": 0, "z": 0.1})
    eng, model, gate = env.build(
        [say("", move), say("", move), say("never sent", ("observe", {}))],
        {"operator": ["end"]})
    res = eng.run(TASK)
    assert len(model.calls) == 2
    assert len(gate.reasons) == 1 and "2 moves in a row" in gate.reasons[0]
    assert "paused" in flow(env.events)
    assert res.solved is False


def test_model_error_pauses_and_the_run_goes_on_after_continue(env):
    from orah.models import ModelError

    def fail(_messages, _tools):
        raise ModelError("server said no")

    eng, model, gate = env.build(
        [fail, say("", ("request_inference", {"plan": "p"}))],
        {"operator": ["continue"], "accept": [("end", None)]})
    eng.run(TASK)
    assert gate.reasons == ["model error: ModelError: server said no"]
    paused = [e.data for e in env.events if e.kind == "phase" and e.data["phase"] == "paused"]
    assert paused == [{"phase": "paused", "reason": gate.reasons[0]}]
    errors = [e.data["message"] for e in env.events if e.kind == "error"]
    assert errors and "arm stopped" not in errors[0] and "server said no" in errors[0]
    assert env.robot.stops == 0
    sent, _ = model.calls[1]
    assert sent[-1].role == "user" and "model error" in sent[-1].text
    assert gate.plans == ["p"]  # the run carried on to the next turn


def test_resume_refused_until_latch_clears(env):
    class StubbornGate(Gate):
        def wait_operator(self, reason):
            self.reasons.append(reason)
            if len(self.reasons) == 2:
                self.robot.latched = False
            return "continue"

    eng, _model, _ = env.build([say("", ("stop", {})),
                               say("", ("request_inference", {"plan": "p"}))],
                              {"accept": [("end", None)]})
    gate = StubbornGate(env.clock, accept=[("end", None)], robot=env.robot)
    eng.gate = gate
    eng.run(TASK)
    assert len(gate.reasons) == 2
    assert "still stopped" in gate.reasons[1]


def test_start_refused_while_stop_latched(env):
    env.robot.latched = True
    eng, _model, _gate = env.build([], {})
    with pytest.raises(engine_mod.RunRefused, match="orah resume"):
        eng.run(TASK)
    assert env.robot.started == []


def test_ctrl_c_stops_arm_and_ends_run(env):
    def boom(messages, tools):
        raise KeyboardInterrupt

    eng, _model, _gate = env.build([say("", ("observe", {})), boom], {})
    with pytest.raises(KeyboardInterrupt):
        eng.run(TASK)
    assert env.robot.stops == 1
    assert env.session.shut
    assert env.log.index("shutdown") < len(env.log)  # kernel killed
    final = env.robot.ended[-1]
    assert final["solved"] is None and "interrupted" in final["note"]
    assert "timing" in final


def test_cancel_ends_run(env):
    eng, model, _gate = env.build([say("", ("observe", {})), say("", ("observe", {}))], {})
    model.on_call = lambda: eng.cancel()
    res = eng.run(TASK)
    assert len(model.calls) == 1
    assert res.solved is False
    assert "ended by the operator" in env.robot.ended[-1]["note"]


def test_cancel_stops_the_arm_and_interrupts_the_kernel_at_once(env):
    eng, model, _gate = env.build([say("", ("observe", {})), say("", ("observe", {}))], {})
    seen = {}

    def on_call():
        eng.cancel()
        seen["log"] = list(env.log)  # before the engine winds down

    model.on_call = on_call
    eng.run(TASK)
    assert seen["log"][-2:] == ["stop", "interrupt"]
    assert "end_run" not in seen["log"]
    assert env.log.index("interrupt") < env.log.index("end_run")


def test_cancel_with_halt_uses_the_operator_stop(env):
    eng, model, _gate = env.build([say("", ("observe", {})), say("", ("observe", {}))], {})
    halts = []
    model.on_call = lambda: eng.cancel(halt=lambda: halts.append("operator stop"))
    eng.run(TASK)
    assert halts == ["operator stop"]
    assert env.robot.stops == 0


def test_critic_and_both_modes(env):
    critic = ScriptedModel([Message(role="assistant",
                                    text='{"solved": true, "reasons": "cube in bin"}')])
    eng, _model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})), say("", ("finish", {"summary": "x"})),
         say("", ("finish", {"summary": "giving up"}))],
        {"accept": [("accept", None)], "verdicts": [FAILED]}, judge_mode="both", critic=critic)
    res = eng.run(TASK)
    v = res.attempts[0].verdict
    assert v["judge"] == "both" and v["solved"] is False and v["critic_agrees"] is False
    assert critic.calls[0][1] == []


def _broken_critic():
    from orah.models import ModelError

    def fail(_messages, _tools):
        raise ModelError("the server answered 400: no")
    return ScriptedModel([fail])


def test_critic_model_error_counts_as_not_solved_and_returns_to_explore(env):
    eng, model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})), say("", ("finish", {"summary": "x"})),
         say("", ("finish", {"summary": "giving up"}))],
        {"accept": [("accept", None)]}, judge_mode="critic", critic=_broken_critic())
    res = eng.run(TASK)
    v = res.attempts[0].verdict
    assert v["solved"] is None and v["judge"] == "critic"
    assert v["reasons"].startswith("critic failed: ModelError: the server answered 400: no")
    back = [m for m in model.calls[2][0] if m.role == "tool"][-1]
    assert "not solved" in back.text and "critic failed: ModelError" in back.text
    verdicts = [e.data for e in env.events if e.kind == "verdict"]
    assert "critic failed" in verdicts[0]["verdict"]["reasons"]


def test_with_both_judges_a_critic_error_leaves_the_human_verdict_deciding(env):
    eng, _model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})), say("", ("finish", {"summary": "x"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]}, judge_mode="both",
        critic=_broken_critic())
    res = eng.run(TASK)
    v = res.attempts[0].verdict
    assert res.solved is True and v["solved"] is True and v["critic_agrees"] is None
    assert v["critic"]["reasons"].startswith("critic failed: ModelError")


def test_library_use_recorded_after_verdict(env):
    eng, _model, _gate = env.build(
        [say("", ("run_python", USE_SKILL)),  # explore use: not recorded
         say("", ("request_inference", {"plan": "p"})),
         say("", ("run_python", USE_SKILL)),
         say("", ("run_python", USE_SKILL)),
         say("", ("finish", {"summary": "x"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]})
    eng.run(TASK)
    assert env.lib.read("pick_place").uses == [{"run_id": "run-1", "solved": True}]


def test_baseline_preset_resolves():
    assert PRESETS == {"baseline": "pick up the green cube"}
    assert resolve_task("baseline") == "pick up the green cube"
    assert resolve_task("  stack the red cube on the blue one ") == (
        "stack the red cube on the blue one")
    with pytest.raises(ValueError):
        resolve_task("  ")


def test_drop_env_from_config():
    # the built-in agents' keys are removed from the code session too
    assert engine_mod.drop_env_for(daemon_config()) == {"K", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"}


def test_timing_written_to_meta(live_daemon, tmp_path):
    from orah.sdk import Robot

    url, app = live_daemon
    runs_dir = app.state.runs.runs_dir
    cfg = daemon_config()
    clock = Clock()
    robot = Robot(url, client="agent")
    session = FakeSession([])
    lib = Library(tmp_path / "lib")
    script = [say("", ("request_inference", {"plan": "p"})), say("", ("finish", {"summary": "x"})),
              say("", ("request_inference", {"plan": "p"})), say("", ("finish", {"summary": "x"}))]
    for m in script:
        m.usage = {"input": 10, "output": 1}
    calls = [0]

    def tick():  # the operator writes in explore (call 1) and during an attempt (call 2)
        calls[0] += 1
        clock.t += 1.5
        if calls[0] in (1, 2):
            eng.say(f"hint {calls[0]}")

    model = ScriptedModel(script, on_call=tick)
    gate = Gate(clock, accept=[("accept", None), ("accept", None)], verdicts=[FAILED, SOLVED])
    cams = FakeCams()
    eng = RunEngine(cfg, model, None, lambda rid: build_tools(
        ToolContext(robot, cams, session, lib, cfg, rid)), session, robot, cams, lib, gate,
        "human", lambda e: None, runs_dir=runs_dir, clock=clock)
    res = eng.run(TASK)
    meta = json.loads((runs_dir / res.run_id / "meta.json").read_text())
    timing = meta["verdict"]["timing"]
    assert timing["explore_s"] == pytest.approx(3.0)
    assert timing["first_request_s"] == pytest.approx(1.5)
    assert timing["attempts"] == [  # each attempt is one model call of 10 + 1 tokens
        {"inference_s": pytest.approx(1.5), "tokens": 11, "solved": False},
        {"inference_s": pytest.approx(1.5), "tokens": 11, "solved": True}]
    assert meta["verdict"]["solved"] is True
    # explore: 2 model calls before each request; inference: 1 call per attempt
    assert timing["tokens"] == {"explore": {"input": 20, "output": 2},
                                "inference": {"input": 20, "output": 2}}
    # the explore hint waits for the next explore segment, never the attempt it preceded
    assert timing["operator_messages"] == {"explore": 1, "inference": 1}
    texts = [json.loads(line) for line in (runs_dir / res.run_id / "events.jsonl").read_text().splitlines()]
    delivered = [(e["payload"].get("phase"), e["payload"]["text"]) for e in texts
                 if e["kind"] == "client.engine.prompt" and e["payload"].get("role") == "operator"]
    assert delivered == [("explore", "hint 1"), ("inference", "hint 2")]
    # engine events reach the run's event log, readable as client.engine.<kind>
    kinds = [json.loads(line)["kind"]
             for line in (runs_dir / res.run_id / "events.jsonl").read_text().splitlines()]
    assert "client.engine.phase" in kinds and "client.engine.verdict" in kinds
    robot.close()


def test_cli_stop_and_resume_as_operator(live_daemon, monkeypatch):
    from typer.testing import CliRunner

    from orah.cli import app

    url, srv = live_daemon
    monkeypatch.setenv("ORAH_URL", url)
    runner = CliRunner()
    res = runner.invoke(app, ["stop"])
    assert res.exit_code == 0, res.output
    assert srv.state.ctl.state()["stop_latched"]
    res = runner.invoke(app, ["resume"])  # client "cli" is an operator: allowed (R31)
    assert res.exit_code == 0, res.output
    assert not srv.state.ctl.state()["stop_latched"]


def test_cli_run_rejects_unknown_judge(tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner

    from orah.cli import app

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(daemon_config().model_dump(mode="json")))
    res = CliRunner().invoke(app, ["task", "baseline", "--judge", "vibes", "--config", str(cfg)])
    assert res.exit_code == 2 and "human, critic or both" in res.output


@pytest.mark.parametrize("decision", [("Accept", None), (None, None), "accept", None])
def test_malformed_gate_decision_ends_run(env, decision):
    eng, model, _gate = env.build([say("", ("request_inference", {"plan": "p"}))],
                                  {"accept": [decision]})
    res = eng.run(TASK)
    assert "restart" not in env.log  # no inference started
    assert len(model.calls) == 1
    assert res.attempts == [] and res.solved is False
    errors = [e.data["message"] for e in env.events if e.kind == "error"]
    assert errors and repr(decision) in errors[0]


def test_abort_stops_arm_before_kernel_shutdown_then_ends(env):
    def boom(messages, tools):
        raise KeyboardInterrupt

    eng, _model, _gate = env.build([boom], {})
    with pytest.raises(KeyboardInterrupt):
        eng.run(TASK)
    tail = [x for x in env.log if x in ("stop", "shutdown", "end_run")]
    assert tail == ["stop", "shutdown", "end_run"]


def test_second_ctrl_c_during_abort_still_ends_run(env):
    def boom(messages, tools):
        raise KeyboardInterrupt

    def stop_again():
        raise KeyboardInterrupt

    env.robot.stop = stop_again
    eng, _model, _gate = env.build([boom], {})
    with pytest.raises(KeyboardInterrupt):
        eng.run(TASK)
    assert env.session.shut
    assert env.robot.ended and env.robot.ended[-1]["solved"] is None


def test_interrupted_attempt_is_recorded(env):
    eng, model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})), say("", ("observe", {})),
         say("", ("observe", {}))], {"accept": [("accept", None)]})
    model.on_call = lambda: (setattr(env.clock, "t", env.clock.t + 1),
                             len(model.calls) == 2 and eng.cancel())
    res = eng.run(TASK)
    assert len(model.calls) == 2
    assert len(res.attempts) == 1
    a = res.attempts[0]
    assert a.verdict == {"solved": None, "attempt_end": "ended by operator"}
    assert a.inference_s == pytest.approx(1.0)
    assert env.robot.ended[-1]["timing"]["attempts"] == [{"inference_s": 1.0, "tokens": 0,
                                                             "solved": None}]


def test_cancel_before_run_is_not_lost(env):
    eng, model, _gate = env.build([say("", ("observe", {}))], {})
    eng.cancel()
    res = eng.run(TASK)
    assert model.calls == []
    assert res.solved is False
    assert "ended by the operator" in env.robot.ended[-1]["note"]
    assert not eng._cancel.is_set()  # cleared at the end, ready for the next run


def test_explore_step_limit_asks_operator(env):
    eng, model, gate = env.build(
        [say("", ("observe", {})), say("", ("observe", {})),
         say("", ("observe", {})), say("", ("request_inference", {"plan": "p"}))],
        {"operator": ["continue"], "accept": [("end", None)]}, explore_steps=2)
    eng.run(TASK)
    assert len(model.calls) == 4
    assert gate.reasons == ["explore step limit reached"]
    sent, _ = model.calls[2]
    assert sent[-1].role == "user" and "more steps" in sent[-1].text


def test_explore_step_limit_end(env):
    eng, model, _gate = env.build([say("", ("observe", {}))] * 2, {"operator": ["end"]},
                                 explore_steps=2)
    res = eng.run(TASK)
    assert len(model.calls) == 2 and res.solved is False


def test_inference_uses_max_steps_explore_uses_explore_steps(env):
    eng, _model, _gate = env.build(
        [say("", ("observe", {})), say("", ("observe", {})),
         say("", ("request_inference", {"plan": "p"})),
         say("", ("observe", {})), say("", ("observe", {})),
         say("", ("finish", {"summary": "giving up"}))],
        {"accept": [("accept", None)], "verdicts": [FAILED]}, max_steps=2, explore_steps=3)
    res = eng.run(TASK)
    assert "step limit (2)" in res.attempts[0].verdict["attempt_end"]


def test_executed_cells_are_credited_even_when_they_fail(env):
    """R38: a cell the kernel ran counts as a use, also when it raised (a failed use)."""
    env.lib.save_skill("drop_it", "def drop_it():\n    pass\n", "drop", [], None)
    eng, _model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})),
         say("", ("run_python", {"code": "from orah_lib import drop_it\nboom"})),
         say("", ("run_python", {"code": "import orah_lib as L\nL.pick_place()"})),
         say("", ("finish", {"summary": "x"})),
         say("", ("finish", {"summary": "give up"}))],  # back in explore
        {"accept": [("accept", None)], "verdicts": [FAILED]})
    eng.run(TASK)
    assert env.lib.read("drop_it").uses == [{"run_id": "run-1", "solved": False}]
    assert env.lib.read("pick_place").uses == [{"run_id": "run-1", "solved": False}]


def test_registry_refused_cell_is_not_credited(env):
    eng, _model, _gate = env.build(
        [say("", ("request_inference", {"plan": "p"})),
         say("", ("run_python", {"code": "from orah_lib import pick_place", "timeout_s": 0})),
         say("", ("finish", {"summary": "x"}))],
        {"accept": [("accept", None)], "verdicts": [SOLVED]})
    eng.run(TASK)
    assert env.session.codes == []  # refused before reaching the kernel
    assert env.lib.read("pick_place").uses == []


def test_every_operator_wait_emits_paused_with_reason(env):
    class StubbornGate(Gate):
        def wait_operator(self, reason):
            self.reasons.append(reason)
            if len(self.reasons) == 2:
                self.robot.latched = False
            return "continue"

    eng, _model, _gate = env.build([say("", ("stop", {})),
                                    say("", ("request_inference", {"plan": "p"}))],
                                   {"accept": [("end", None)]})
    eng.gate = StubbornGate(env.clock, accept=[("end", None)], robot=env.robot)
    eng.run(TASK)
    paused = [e.data for e in env.events if e.kind == "phase" and e.data["phase"] == "paused"]
    assert [p["reason"] for p in paused] == eng.gate.reasons
    assert len(paused) == 2


def test_step_limit_pause_carries_reason(env):
    eng, _model, _gate = env.build([say("", ("observe", {}))] * 2, {"operator": ["end"]},
                                   explore_steps=2)
    eng.run(TASK)
    paused = [e.data for e in env.events if e.kind == "phase" and e.data["phase"] == "paused"]
    assert paused == [{"phase": "paused", "reason": "explore step limit reached"}]


def test_terminal_gate_words_prompt_by_reason():
    prompts = []

    def ask(p):
        prompts.append(p)
        return ""

    gate = engine_mod.TerminalGate(input_fn=ask, print_fn=lambda *_: None)
    assert gate.wait_operator("explore step limit reached") == "continue"
    assert gate.wait_operator("move watchdog: no heartbeat") == "continue"
    assert prompts[0].startswith("explore step limit reached: press Enter to continue exploring "
                                 "or type 'end'")
    assert "orah resume" not in prompts[0]
    assert prompts[1].startswith("arm stopped: move watchdog: no heartbeat. Run `orah resume`")
    assert gate.wait_operator("model error: APITimeoutError: Request timed out.") == "continue"
    assert prompts[2].startswith("the model call failed (model error: APITimeoutError")
    assert "orah resume" not in prompts[2]


def test_cli_run_failure_is_one_clean_line(live_daemon, tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner

    import orah.models
    import orah.session
    from orah.cli import app

    url, _srv = live_daemon
    port = int(url.rsplit(":", 1)[1])
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))
    raw = daemon_config().model_dump(mode="json")
    raw["daemon"]["port"] = port
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(raw))

    class Broken:
        def complete(self, messages, tools):
            raise RuntimeError("the kernel fell over")  # a model error pauses instead

    monkeypatch.setattr(orah.models, "make_model", lambda *a, **k: Broken())
    monkeypatch.setattr(orah.session, "CodeSession", lambda *a, **k: FakeSession([]))
    res = CliRunner().invoke(app, ["task", "baseline", "--config", str(cfg)])
    assert res.exit_code == 1, res.output
    assert "Traceback" not in res.output
    assert "the kernel fell over" in res.output
    assert "folder:" in res.output


def test_token_limit_ends_the_run_as_not_solved(live_daemon, tmp_path):
    from orah.sdk import Robot

    url, app = live_daemon
    runs_dir = app.state.runs.runs_dir
    cfg = daemon_config()
    robot = Robot(url, client="agent")
    session = FakeSession([])
    lib = Library(tmp_path / "lib")
    script = [say("", ("robot_state", {})) for _ in range(5)]
    for m in script:
        m.usage = {"input": 400, "output": 100}
    model = ScriptedModel(script)
    cams = FakeCams()
    events: list = []
    eng = RunEngine(cfg, model, None, lambda rid: build_tools(
        ToolContext(robot, cams, session, lib, cfg, rid)), session, robot, cams, lib,
        Gate(Clock()), "human", events.append, runs_dir=runs_dir, max_tokens=1200)
    res = eng.run(TASK)
    meta = json.loads((runs_dir / res.run_id / "meta.json").read_text())
    assert res.solved is False and meta["verdict"]["solved"] is False
    assert "token limit reached (1,500 of 1,200)" in meta["verdict"]["note"]
    assert meta["verdict"]["timing"]["max_tokens"] == 1200
    assert len(model.calls) == 3  # the turn that crossed the limit was the last one
    seen = (res.folder / "transcript.jsonl").read_text()
    assert "tokens used this run: 500 of 1,200 (42%)" in seen  # the agent sees its budget
    robot.close()


def test_turn_limits_are_off_by_default_with_a_token_limit():
    from orah.agent.loop import NO_TURN_LIMIT
    from orah.cli import turn_limits

    assert turn_limits(None, None, None) == (40, 80)
    assert turn_limits(None, None, 10_000_000) == (NO_TURN_LIMIT, NO_TURN_LIMIT)
    assert turn_limits(25, None, 10_000_000) == (25, NO_TURN_LIMIT)  # explicit ones stay
    assert turn_limits(None, 30, None) == (40, 30)


def test_budget_line_reminds_to_write_notes(live_daemon, tmp_path):
    from orah.agent.engine import NOTE_REMINDER_TURNS
    from orah.sdk import Robot

    url, app = live_daemon
    cfg = daemon_config()
    robot = Robot(url, client="agent")
    session = FakeSession([])
    lib = Library(tmp_path / "lib")
    n = NOTE_REMINDER_TURNS
    script = ([say("", ("robot_state", {})) for _ in range(n)]
              + [say("", ("save_note", {"name": "scene", "text": "x"}))]
              + [say("", ("robot_state", {})), say("", ("finish", {}))])
    eng = RunEngine(cfg, ScriptedModel(script), None, lambda rid: build_tools(
        ToolContext(robot, FakeCams(), session, lib, cfg, rid)), session, robot, FakeCams(),
        lib, Gate(Clock()), "human", lambda e: None, runs_dir=app.state.runs.runs_dir,
        explore_steps=n + 5)
    eng.run(TASK)
    tools = [json.loads(line)["text"] for line in
             (eng.folder / "transcript.jsonl").read_text().splitlines()
             if json.loads(line)["role"] == "tool"]
    hint = "add what you found to a note"
    assert hint not in tools[n - 2] and f"no note written in {n} turns" in tools[n - 1]
    assert hint not in tools[n] and hint not in tools[n + 1]  # save_note reset the count
    robot.close()


def test_notes_are_given_back_every_few_explore_turns(live_daemon, tmp_path):
    from orah.agent.engine import NOTES_DIGEST_TURNS
    from orah.sdk import Robot

    url, app = live_daemon
    cfg = daemon_config()
    robot = Robot(url, client="agent")
    session = FakeSession([])
    lib = Library(tmp_path / "lib")
    lib.save_note("old", "from an earlier run", [], "r0")  # not written in this run
    n = NOTES_DIGEST_TURNS
    script = ([say("", ("save_note", {"name": "gripper", "text": "moving jaw is left"}))]
              + [say("", ("robot_state", {})) for _ in range(n + 1)]
              + [say("", ("finish", {}))])
    eng = RunEngine(cfg, ScriptedModel(script), None, lambda rid: build_tools(
        ToolContext(robot, FakeCams(), session, lib, cfg, rid)), session, robot, FakeCams(),
        lib, Gate(Clock()), "human", lambda e: None, runs_dir=app.state.runs.runs_dir,
        explore_steps=n + 5)
    eng.run(TASK)
    rows = [json.loads(line) for line in (eng.folder / "transcript.jsonl").read_text().splitlines()]
    digests = [r["text"] for r in rows if r["role"] == "user" and "[your notes so far" in r["text"]]
    assert len(digests) == 1
    assert "### gripper\nmoving jaw is left" in digests[0] and "earlier run" not in digests[0]
    robot.close()


def test_max_tokens_parses_k_and_m():
    from orah.cli import parse_tokens

    assert parse_tokens("10M") == 10_000_000 and parse_tokens("500k") == 500_000
    assert parse_tokens("2000") == 2000 and parse_tokens(None) is None and parse_tokens("0") is None
    with pytest.raises(Exception, match="500k"):
        parse_tokens("ten")


# ---- inference only runs ------------------------------------------------------------------

def test_request_inference_keeps_the_plan_with_the_library(env):
    eng, _m, _g = env.build(
        [say("", ("request_inference", {"plan": "p1"})),
         say("", ("request_inference", {"plan": "call pick_place"})),
         say("", ("finish", {"summary": "done"}))],
        {"accept": [("reject", "not yet"), ("accept", None)], "verdicts": [SOLVED]})
    eng.run(TASK)
    assert env.lib.last_plan() == "call pick_place"  # the latest one


def test_inference_mode_runs_one_attempt_from_the_saved_plan(env):
    env.lib.save_plan("call pick_place")
    eng, model, gate = env.build(
        [say("", ("run_python", USE_SKILL)), say("", ("finish", {"summary": "placed"}))],
        {"verdicts": [SOLVED]})
    res = eng.run(TASK, mode="inference")
    assert flow(env.events) == ["inference", "judging", "verdict", "done"]  # no explore
    assert res.solved is True and len(res.attempts) == 1
    assert gate.plans == []  # nobody had to accept anything
    system = model.calls[0][0][0].text
    assert "call pick_place" in system and "inference attempt" in system
    assert "request_inference" not in model.calls[0][1]
    assert not (res.folder / "transcript.jsonl").exists()
    assert (res.folder / "transcript-attempt-1.jsonl").is_file()


def test_inference_mode_without_a_plan_still_runs_and_a_failure_ends_the_run(env):
    eng, model, _g = env.build([say("", ("finish", {"summary": "missed"}))],
                               {"verdicts": [FAILED]})
    res = eng.run(TASK, mode="inference")
    assert "No plan was saved" in model.calls[0][0][0].text
    assert res.solved is False and len(res.attempts) == 1  # no going back to explore
    assert res.attempts[0].verdict["note"] == "cube missed the bin"


def test_unknown_run_mode_is_refused(env):
    eng, _m, _g = env.build([], {})
    with pytest.raises(ValueError, match="mode"):
        eng.run(TASK, mode="dream")


def test_attempts_cannot_write_the_library_and_count_their_own_tokens(env):
    script = [say("look", ("observe", {})),
              say("", ("request_inference", {"plan": "call pick_place"})),
              say("", ("run_python", USE_SKILL)),
              say("", ("finish", {"summary": "placed"}))]
    for m, used in zip(script, (1000, 2000, 30, 4), strict=True):
        m.usage = {"input": used, "output": 0}
    eng, model, _g = env.build(script, {"accept": [("accept", None)], "verdicts": [SOLVED]})
    res = eng.run(TASK)
    explore_tools, attempt_tools = model.calls[0][1], model.calls[2][1]
    assert {"save_skill", "save_note"} <= set(explore_tools)
    assert not {"save_skill", "save_note"} & set(attempt_tools)
    assert {"read_entry", "search_library"} <= set(attempt_tools)
    assert "read only" in model.calls[2][0][0].text
    assert "can only read the library" in model.calls[0][0][0].text  # explore knows it too
    # each scripted model call reports usage; the attempt's tokens are only its own calls
    assert res.attempts[0].tokens == 34  # the two attempt calls, not the 3000 of explore
    tok = [e.data for e in env.events if e.kind == "tokens"]
    assert tok[-1]["attempt"] == {"input": 34, "output": 0}
    assert "attempt" not in tok[0]  # explore turns have no attempt counter
    verdict = next(e for e in env.events if e.kind == "verdict")
    assert verdict.data["tokens"] == 34
