import numpy as np
from conftest import ScriptedModel

from orah.agent import judge
from orah.agent.prompts import CRITIC_PROMPT
from orah.models import Message


class Cams:
    def names(self):
        return ["wrist", "overview"]

    def grab(self, name):
        return np.zeros((480, 640, 3), np.uint8)


class Robot:
    def state(self):
        return {"joints": {"gripper": 3.0}, "ee_pose": {"xyz": [0.2, 0.0, 0.1], "rpy": None},
                "moving": False, "torque": True, "stop_latched": False}


def reply(text):
    return Message(role="assistant", text=text)


def test_critic_gets_fresh_context():
    model = ScriptedModel([reply('{"solved": true, "reasons": "cube is in the bin"}')])
    v = judge.critic_verdict(model, "place the green cube in the grey bin", Cams(), Robot())
    assert v["solved"] is True
    assert v["reasons"] == "cube is in the bin"
    assert v["judge"] == "critic"
    sent, tools = model.calls[0]
    assert tools == []  # the critic cannot act
    assert [m.role for m in sent] == ["system", "user"]  # no actor transcript
    assert sent[0].text == CRITIC_PROMPT
    assert "place the green cube in the grey bin" in sent[1].text
    assert "0.2" in sent[1].text  # robot state included
    assert [im.label for im in sent[1].images] == ["wrist", "overview"]


def test_critic_json_inside_prose_is_parsed():
    model = ScriptedModel([reply('Looking closely.\n```json\n{"solved": false, "reasons": "no"}\n```')])
    assert judge.critic_verdict(model, "t", Cams(), Robot())["solved"] is False


def test_critic_unparseable_gives_none():
    for text in ["I think it worked", '{"solved": "yes"}', ""]:
        model = ScriptedModel([reply(text)])
        v = judge.critic_verdict(model, "t", Cams(), Robot())
        assert v["solved"] is None, text
        assert "unparseable" in v["reasons"]


def test_critic_model_error_gives_none():
    class Broken:
        def complete(self, messages, tools):
            raise RuntimeError("503")

    v = judge.critic_verdict(Broken(), "t", Cams(), Robot())
    assert v["solved"] is None and "503" in v["reasons"]


def test_combine_human_is_truth():
    human = {"solved": False, "note": "cube fell off", "judge": "human"}
    critic = {"solved": True, "reasons": "looks placed", "judge": "critic"}
    v = judge.combine(human, critic)
    assert v["solved"] is False
    assert v["judge"] == "both"
    assert v["critic_agrees"] is False
    assert v["human"] == human and v["critic"] == critic
    assert judge.combine({**human, "solved": True}, critic)["critic_agrees"] is True
    assert judge.combine(human, {**critic, "solved": None})["critic_agrees"] is None


def test_human_verdict_from_prompts():
    answers = iter(["y", "it is in the bin"])
    v = judge.human_verdict("t", input_fn=lambda _prompt: next(answers))
    assert v == {"solved": True, "note": "it is in the bin", "judge": "human"}
    answers = iter(["maybe", "n", ""])
    v = judge.human_verdict("t", input_fn=lambda _prompt: next(answers))
    assert v["solved"] is False
    answers = iter(["?", ""])
    assert judge.human_verdict("t", input_fn=lambda _p: next(answers))["solved"] is None
