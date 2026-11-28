from pathlib import Path

from orah.agent.prompts import explore_prompt
from orah.config import OrahConfig, load_config

EXAMPLE = Path(__file__).parent.parent / "examples" / "config.example.yaml"


def test_prompt_describes_a_sector_workspace():
    text = explore_prompt(load_config(EXAMPLE), [], [])
    assert "turning axis (the vertical line x = 0.0388 m, y = 0)" in text
    assert "[0.12, 0.35] m" in text and "[-60.0, 60.0] degrees" in text
    assert "Workspace box" not in text


def test_prompt_describes_a_box_workspace():
    raw = load_config(EXAMPLE).model_dump()
    raw["robot"]["workspace"] = {"x": [0.1, 0.4], "y": [-0.25, 0.25], "z": [0.0, 0.3]}
    text = explore_prompt(OrahConfig.model_validate(raw), [], [])
    assert "Workspace box the gripper tip must stay in: x [0.1, 0.4], y [-0.25, 0.25]" in text


def test_explore_prompt_gives_method_api_and_conventions():
    from orah.agent.prompts import explore_prompt, inference_prompt

    cfg = load_config(EXAMPLE)
    text = explore_prompt(cfg, [], [])
    for needle in ("## How to explore", "first principles", "say what result you expect",
                   "robot.move_joints(*, speed=1.0, **joints)", "Check `.status` after every move",
                   "`.tip_xyz`", "from orah.kinematics import Kinematics", "R's third column",
                   "do not read or list files outside the session", "tokens used this run", "on the gripper, moving with it"):
        assert needle in text, needle
    # the inference attempt gets the API and conventions, but not the exploration method
    inf = inference_prompt(cfg, [], "plan", [])
    assert "robot.move_joints(*, speed=1.0, **joints)" in inf and "## How to explore" not in inf
