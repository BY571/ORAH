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


@pytest.mark.parametrize("status", ["stopped", "watchdog"])
def test_stopped_tells_operator_resume(ctx, tools, status):
    ctx.robot.result = MoveResult(status, "stop requested")
    t = tools["home"].handler({}).text
    assert "orah resume" in t and "stop requested" in t


def test_stop_calls_robot(ctx, tools):
    r = tools["stop"].handler({})
    assert ctx.robot.calls[0][0] == "stop" and "orah resume" in r.text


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


def test_finish(tools):
    assert "all done" in tools["finish"].handler({"summary": "all done"}).text
