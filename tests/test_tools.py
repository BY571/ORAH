import numpy as np
import pytest
from conftest import daemon_config

from orah.config import ComputeCfg
from orah.library import Library
from orah.motion import MoveResult
from orah.sdk import OrahError
from orah.session import ExecResult
from orah.tools import Tool, ToolContext, ToolResult, build_tools

NAMES = [
    "observe", "robot_state", "move_joints", "move_to", "move_delta", "gripper", "home",
    "stop", "run_python", "list_compute", "search_library", "read_entry", "save_skill",
    "save_note", "finish",
]


class FakeRobot:
    def __init__(self):
        self.calls = []
        self.result = MoveResult("done", "", {"gripper": 10.0})
        self.raise_exc = None

    def _rec(self, name, *a, **kw):
        if self.raise_exc:
            raise self.raise_exc
        self.calls.append((name, a, kw))
        return self.result

    def state(self):
        if self.raise_exc:
            raise self.raise_exc
        return {"joints": {"gripper": 1.0}, "ee_pose": {"xyz": [0.1, 0, 0.2], "rpy": None},
                "moving": False, "torque": True, "stop_latched": False, "stop_reason": None}

    def move_joints(self, **kw):
        return self._rec("move_joints", **kw)

    def move_to(self, *a, **kw):
        return self._rec("move_to", *a, **kw)

    def move_delta(self, *a, **kw):
        return self._rec("move_delta", *a, **kw)

    def gripper(self, *a):
        return self._rec("gripper", *a)

    def home(self):
        return self._rec("home")

    def stop(self):
        self.calls.append(("stop", (), {}))


class FakeCams:
    def __init__(self, broken=()):
        self.broken = set(broken)

    def names(self):
        return ["wrist", "overview"]

    def grab(self, name):
        if name in self.broken:
            raise OrahError(f"camera {name!r} is busy")
        return np.zeros((4, 4, 3), np.uint8)


class FakeSession:
    def __init__(self, result=None):
        self.result = result or ExecResult("hi\n", None)
        self.timeout_s = 60.0
        self.calls = []

    def run(self, code, timeout_s=None):
        self.calls.append((code, timeout_s))
        return self.result


@pytest.fixture
def ctx(tmp_path):
    cfg = daemon_config().model_copy(update={"compute": {
        "gym1": ComputeCfg(kind="jetson", reach="ssh gym1", use=["inference"],
                           description="Jetson Orin")}})
    return ToolContext(FakeRobot(), FakeCams(), FakeSession(), Library(tmp_path / "lib"),
                       cfg, "run1")


@pytest.fixture
def tools(ctx):
    return {t.name: t for t in build_tools(ctx)}


def test_tool_names_exact(ctx):
    assert [t.name for t in build_tools(ctx)] == NAMES


def test_schemas_are_valid_json_schema(ctx):
    for t in build_tools(ctx):
        assert isinstance(t, Tool)
        assert t.schema["type"] == "object", t.name
        assert isinstance(t.schema["properties"], dict)
        assert set(t.schema.get("required", [])) <= set(t.schema["properties"])
        assert t.description


def test_move_to_schema_documents_rpy_rule(tools):
    s = tools["move_to"].schema
    assert s["required"] == ["x", "y", "z"]
    d = tools["move_to"].description
    assert "all three" in d and "metres" in d and "safety" in d


def test_observe_returns_one_image_per_camera(tools):
    r = tools["observe"].handler({})
    assert [label for label, _ in r.images] == ["wrist", "overview"]
    assert r.images[0][1].shape == (4, 4, 3)


def test_observe_subset_and_unknown(tools):
    r = tools["observe"].handler({"cameras": ["wrist", "nope"]})
    assert [label for label, _ in r.images] == ["wrist"]
    assert "nope" in r.text


def test_observe_broken_camera_reports_error_text(ctx):
    ctx.cams = FakeCams(broken={"wrist"})
    r = {t.name: t for t in build_tools(ctx)}["observe"].handler({})
    assert [label for label, _ in r.images] == ["overview"]
    assert "wrist" in r.text and "busy" in r.text


def test_robot_state_text(tools):
    t = tools["robot_state"].handler({}).text
    assert "gripper" in t and "0.1" in t


def test_run_python_passes_images_through(ctx, tools):
    img = np.ones((2, 2, 3), np.uint8)
    ctx.session.result = ExecResult("out", "boom", [img, img])
    r = tools["run_python"].handler({"code": "x", "timeout_s": 5})
    assert [label for label, _ in r.images] == ["image 1", "image 2"]
    assert "out" in r.text and "boom" in r.text
    assert ctx.session.calls == [("x", 5)]


def test_run_python_missing_code(tools):
    assert tools["run_python"].handler({}).text.startswith("error:")


def test_list_compute_mentions_gym1(tools):
    t = tools["list_compute"].handler({}).text
    assert "gym1" in t and "not supported yet" in t


def test_handler_exception_becomes_error_text(ctx, tools):
    ctx.robot.raise_exc = OrahError("daemon down")
    for name, args in [("robot_state", {}), ("home", {}), ("gripper", {"opening": 5})]:
        r = tools[name].handler(args)
        assert r.text.startswith("error:") and "daemon down" in r.text
    ctx.robot.raise_exc = RuntimeError("weird")
    assert tools["home"].handler({}).text.startswith("error:")


def test_every_handler_survives_empty_args(tools):
    for t in tools.values():
        assert isinstance(t.handler({}), ToolResult)


def test_move_to_position_only(ctx, tools):
    r = tools["move_to"].handler({"x": 0.2, "y": 0, "z": 0.1})
    assert ctx.robot.calls[0][0] == "move_to"
    assert "done" in r.text


def test_move_to_partial_rpy_is_error(ctx, tools):
    r = tools["move_to"].handler({"x": 0.2, "y": 0, "z": 0.1, "roll": 0.0})
    assert r.text.startswith("error:") and "roll, pitch, yaw" in r.text
    assert ctx.robot.calls == []


def test_move_joints_passes_joints_and_speed(ctx, tools):
    tools["move_joints"].handler({"joints": {"shoulder_pan": 10}, "speed": 0.5})
    assert ctx.robot.calls[0] == ("move_joints", (), {"shoulder_pan": 10, "speed": 0.5})


def test_move_joints_requires_dict(tools):
    assert tools["move_joints"].handler({"joints": [1]}).text.startswith("error:")


def test_rejected_move_is_text_with_reason(ctx, tools):
    ctx.robot.result = MoveResult("rejected", "below table")
    r = tools["move_delta"].handler({"dz": -1})
    assert not r.text.startswith("error:") and "rejected" in r.text and "below table" in r.text


def test_backend_error_move_is_text_not_a_tool_error(ctx, tools):
    ctx.robot.result = MoveResult("error", "arm backend error during the move: OSError: io")
    r = tools["move_delta"].handler({"dz": -0.01})
    assert not r.text.startswith("error:")
    assert r.text.startswith("move error: arm backend error") and "robot_state" in r.text


@pytest.mark.parametrize("status", ["stopped", "watchdog"])
def test_stopped_tells_operator_resume(ctx, tools, status):
    ctx.robot.result = MoveResult(status, "stop requested")
    t = tools["home"].handler({}).text
    assert "operator must resume the arm" in t and "stop requested" in t


@pytest.mark.parametrize("by, expect, absent", [
    ("code-session", "your next run_python cell resumes the arm", "call finish"),
    ("operator", "call finish", "resumes the arm by itself"),
])
def test_robot_state_tells_who_clears_a_stop(ctx, tools, monkeypatch, by, expect, absent):
    st = {**ctx.robot.state(), "stop_latched": True, "latched_by": by,
          "stop_reason": "stop is latched"}
    monkeypatch.setattr(ctx.robot, "state", lambda: st)
    t = tools["robot_state"].handler({}).text
    assert expect in t and absent not in t


def test_stop_calls_robot(ctx, tools):
    r = tools["stop"].handler({})
    assert ctx.robot.calls[0][0] == "stop" and "operator must resume the arm" in r.text


def test_save_skill_and_read_and_search(ctx, tools):
    code = "def pick(x):\n    return x\n"
    r = tools["save_skill"].handler(
        {"name": "pick", "code": code, "description": "pick things", "tags": ["grasp"]})
    assert "from orah_lib import pick" in r.text
    assert "def pick" in tools["read_entry"].handler({"name": "pick"}).text
    assert "pick" in tools["search_library"].handler({"query": "grasp"}).text


def test_save_skill_bad_code_is_error(tools):
    r = tools["save_skill"].handler(
        {"name": "pick", "code": "def other(): pass", "description": "d", "tags": []})
    assert r.text.startswith("error:")


def test_save_note_and_missing_entry(tools):
    assert not tools["save_note"].handler({"name": "n", "text": "t", "tags": []}).text.startswith("error")
    assert tools["read_entry"].handler({"name": "zzz"}).text.startswith("error:")
    assert "no matches" in tools["search_library"].handler({"query": "qqq"}).text


def test_save_note_append_via_tool(tools):
    tools["save_note"].handler({"name": "scene", "text": "a", "tags": []})
    res = tools["save_note"].handler({"name": "scene", "text": "b", "append": True})
    assert res.text.startswith("added to note scene")
    assert tools["read_entry"].handler({"name": "scene"}).text.endswith("a\n\nb")
    assert tools["save_note"].handler({"name": "scene", "text": "c",
                                       "append": "yes"}).text.startswith("error")


def test_finish(tools):
    assert "all done" in tools["finish"].handler({"summary": "all done"}).text


class _Spy(dict):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.read = set()

    def get(self, k, d=None):
        self.read.add(k)
        return super().get(k, d)

    def __getitem__(self, k):
        self.read.add(k)
        return super().__getitem__(k)


_SAMPLE = {"string": "a", "number": 0.1, "object": {"gripper": 5}, "array": ["wrist"]}


def _minimal(schema):
    return {k: _SAMPLE[schema["properties"][k]["type"]] for k in schema.get("required", [])}


def _tool_names():
    return NAMES


@pytest.mark.parametrize("name", NAMES)
def test_minimal_valid_args_succeed(ctx, name):
    t = {t.name: t for t in build_tools(ctx)}[name]
    args = _minimal(t.schema)
    if name == "read_entry":
        ctx.library.save_note("a", "text", [], None)
    if name == "move_delta":
        args = {"dz": 0.01}
    if name == "save_skill":
        args = {"name": "a", "code": "def a():\n    pass\n", "description": "d"}
    r = t.handler(args)
    assert not r.text.startswith("error"), (name, r.text)


@pytest.mark.parametrize("name", NAMES)
def test_handler_reads_only_schema_keys(ctx, name):
    t = {t.name: t for t in build_tools(ctx)}[name]
    spy = _Spy(_minimal(t.schema))
    t.handler(spy)
    assert spy.read <= set(t.schema["properties"]), (name, spy.read)


def test_numeric_strings_accepted(ctx, tools):
    tools["move_to"].handler({"x": "0.2", "y": "0", "z": "0.1"})
    tools["move_joints"].handler({"joints": {"shoulder_pan": "10"}})
    assert ctx.robot.calls[0][1][0] == 0.2
    assert ctx.robot.calls[1][2]["shoulder_pan"] == 10.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "nan", "inf", "abc", True])
def test_non_finite_or_bad_numbers_rejected(ctx, tools, bad):
    assert tools["gripper"].handler({"opening": bad}).text.startswith("error:")
    assert tools["move_joints"].handler({"joints": {"gripper": bad}}).text.startswith("error:")
    assert ctx.robot.calls == []


def test_observe_bare_string_and_empty_list(tools):
    r = tools["observe"].handler({"cameras": "wrist"})
    assert [n for n, _ in r.images] == ["wrist"]
    r = tools["observe"].handler({"cameras": []})
    assert [n for n, _ in r.images] == ["wrist", "overview"]


def test_invalid_arguments_marker(ctx, tools):
    r = tools["home"].handler({"_invalid_arguments": '{"x": '})
    assert r.text.startswith("error: your arguments were not valid JSON")
    assert '{"x": ' in r.text and "resend" in r.text
    assert ctx.robot.calls == []


def test_move_delta_needs_an_axis(ctx, tools):
    r = tools["move_delta"].handler({})
    assert r.text.startswith("error:") and "dx" in r.text
    assert ctx.robot.calls == []


@pytest.mark.parametrize("name,args", [
    ("move_to", {"x": 0, "y": 0, "z": 0, "rool": 1}),
    ("move_delta", {"dz": 0.1, "dq": 1}),
    ("gripper", {"opening": 5, "speed": 1}),
    ("home", {"speed": 1}),
    ("move_joints", {"shoulder_pan": 5}),
])
def test_unknown_keys_rejected_naming_allowed(ctx, tools, name, args):
    r = tools[name].handler(args)
    assert r.text.startswith("error:") and "allowed" in r.text
    assert ctx.robot.calls == []


def test_stop_is_operator_only_text(tools):
    d = tools["stop"].description
    assert d.startswith("After calling this you cannot move again in this run;")
    assert "call finish" in d
    assert "you cannot clear this; tell the operator what happened and call finish" in \
        tools["stop"].handler({}).text


def test_stopped_move_says_cannot_clear(ctx, tools):
    ctx.robot.result = MoveResult("stopped", "x")
    assert "you cannot clear this; tell the operator what happened and call finish" in \
        tools["home"].handler({}).text


@pytest.mark.parametrize("t", [0, 0.5, 601, -3, "x"])
def test_run_python_timeout_range(ctx, tools, t):
    assert tools["run_python"].handler({"code": "1", "timeout_s": t}).text.startswith("error:")
    assert ctx.session.calls == []


def test_run_python_timeout_above_session_default_allowed(ctx, tools):
    tools["run_python"].handler({"code": "1", "timeout_s": 300})
    assert ctx.session.calls == [("1", 300)]
    tools["run_python"].handler({"code": "2"})
    assert ctx.session.calls[-1] == ("2", None)  # omitted: the session default applies


def test_no_file_level_noqa():
    from pathlib import Path

    import orah.tools as m
    assert "ruff: noqa" not in Path(m.__file__).read_text()


@pytest.mark.parametrize("name", ["move_joints", "move_to", "move_delta", "home"])
def test_move_tools_warn_slow_moves(tools, name):
    d = tools[name].description
    assert "tip speed" in d and "tens of seconds" in d


def test_run_python_description_mentions_move_timeout(tools):
    d = tools["run_python"].description
    assert "timeout_s long enough for its moves" in d and "timeout stops the arm" in d
    assert "default 60 s" in d and "max 600 s" in d


def test_agent_facing_texts_never_name_operator_commands():
    # R45: an agent that reads `orah resume` may run it through a shell tool
    from orah import motion, safety, session, tools

    texts = [motion.LATCHED, motion.LATCHED_WATCHDOG, motion.OPERATOR_ONLY_RESUME,
             *motion._REASONS.values(), tools.RESUME_HINT, session.OPERATOR_STOPPED,
             safety.RECOVERY_HEAD]
    ctx_tools = {t.name: t for t in build_tools(_ctx_for_texts())}
    texts.append(ctx_tools["stop"].description)
    for text in texts:
        assert "orah resume" not in text and "orah relax" not in text, text
    for text in (motion.LATCHED, motion.LATCHED_WATCHDOG, tools.RESUME_HINT,
                 session.OPERATOR_STOPPED):
        assert "the operator must resume the arm" in text, text


def _ctx_for_texts():
    return ToolContext(robot=None, cams=None, session=None, library=None,
                       cfg=daemon_config(), run_id=None)
