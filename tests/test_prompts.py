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
    for needle in ("## How to explore", "Learn by experiment, not by derivation", "say what result you expect",
                   "robot.move_joints(*, speed=1.0, **joints)", "Check `.status` after every move",
                   "`.tip_xyz`", "from orah.kinematics import Kinematics", "R's third column",
                   "do not read or list files outside the session", "tokens used this run", "on the gripper, moving with it"):
        assert needle in text, needle
    # the inference attempt gets the API and conventions, but not the exploration method
    inf = inference_prompt(cfg, [], "plan", [])
    assert "robot.move_joints(*, speed=1.0, **joints)" in inf and "## How to explore" not in inf


def test_robot_frame_gives_reachable_fingers_down_and_jaw_geometry():
    from orah.agent.prompts import inference_prompt

    cfg = load_config(EXAMPLE)
    for text in (explore_prompt(cfg, [], []), inference_prompt(cfg, [], "plan", [])):
        # (pi, 0, 0) is out of wrist_roll's range ahead of the arm; pan + pi/2 is reachable
        assert "yaw = pan + pi/2, where pan = atan2(y, x - 0.0388)" in text
        assert "points them straight down" not in text
        assert "at the end of the fixed jaw" in text and "It is not between the jaws" in text
        assert "rejected as unreachable" in text and "about 0.06 m at 0.25 m" in text
        assert "lens is about 11 cm from the fingertips" in text
        assert "`robot`, `cams`, `show`, `np` and `cv2` work in it" in text or "## Skills" not in text


def test_notes_are_presented_as_memory_in_explore_only():
    from orah.agent.prompts import inference_prompt

    cfg = load_config(EXAMPLE)
    text = explore_prompt(cfg, [], [])
    assert "## Notes are your memory" in text and "`append: true`" in text
    assert "run an experiment instead of thinking longer" in text
    assert "check that the object is between the two jaws" in text
    inf = inference_prompt(cfg, [], "plan", [])
    assert "## Notes are your memory" not in inf
    assert "Read the notes listed below with read_entry first" in inf
