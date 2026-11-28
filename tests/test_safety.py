import itertools

import numpy as np
import pytest

from orah.config import RobotCfg
from orah.kinematics import PAN_AXIS_X_M, Kinematics
from orah.safety import Envelope, SafetyViolation, workspace_terms

LIMITS = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-96.8, 96.8),
    "wrist_flex": (-95.0, 95.0),
    "wrist_roll": (-157.0, 163.0),
    "gripper": (0.0, 100.0),
}
HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -60.0,
    "elbow_flex": 60.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}


def _cfg(**over) -> RobotCfg:
    raw = {
        "backend": "fake",
        "port": "x",
        "robot_id": "t",
        "table_z": 0.0,
        "table_margin": 0.01,
        "workspace": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)},
        "home": HOME,
    }
    raw.update(over)
    return RobotCfg.model_validate(raw)


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def _env(kin, **over) -> Envelope:
    return Envelope(_cfg(**over), kin, LIMITS)


def _min_z(kin, j):
    return min(p[2] for p in kin.fk_points(j).values())


def _violates(kin, wp):
    clearance = {"elbow": 0.03, "wrist": 0.03, "gripper_tip": 0.0}
    return any(p[2] < 0.01 + clearance[n] for n, p in kin.fk_points(wp).items())


def test_plan_respects_speed(kin):
    start = {**HOME, "shoulder_pan": 0.0}
    goal = {**HOME, "shoulder_pan": 90.0}
    wps = _env(kin).plan(start, goal, max_speed_dps=60.0, tick_s=0.02)
    assert len(wps) >= 75
    seq = [start, *wps]
    for a, b in itertools.pairwise(seq):
        assert max(abs(b[n] - a[n]) for n in a) <= 1.2 + 1e-6
    assert wps[-1] == goal


def test_safe_path_passes(kin):
    env = _env(kin)
    goal = {**HOME, "shoulder_lift": -30.0, "elbow_flex": 40.0}
    env.check_path(env.plan(HOME, goal, 60.0))


def test_path_into_table_rejected(kin):
    goal = {**HOME, "shoulder_lift": 60.0, "elbow_flex": 60.0, "wrist_flex": 40.0}
    assert kin.fk(goal).xyz[2] < 0.0  # the goal tip really is below the table
    env = _env(kin)
    wps = env.plan(HOME, goal, 60.0)
    with pytest.raises(SafetyViolation, match="table") as ei:
        env.check_path(wps)
    expected = next(i for i, w in enumerate(wps) if _violates(kin, w))
    assert "table" in ei.value.reason
    assert ei.value.waypoint_index == expected > 0


def test_path_crossing_table_midway_rejected(kin):
    # Both endpoints are well above the table; the straight joint line sweeps below it.
    start = {**HOME, "shoulder_lift": -100.0, "elbow_flex": 90.0}
    goal = {**HOME, "shoulder_lift": 90.0, "elbow_flex": 90.0}
    assert _min_z(kin, start) > 0.05 and _min_z(kin, goal) > 0.05
    env = _env(kin)
    wps = env.plan(start, goal, 60.0)
    mid = wps[len(wps) // 2]
    assert _min_z(kin, mid) < 0.0  # verified via fk: the interpolation really dips
    env.check_joints(start)
    env.check_joints(goal)
    # endpoints alone pass the safety check, the path does not
    env.check_path([start, goal])
    with pytest.raises(SafetyViolation, match="table") as ei:
        env.check_path(wps)
    assert 0 < ei.value.waypoint_index < len(wps) - 1


def test_outside_box_rejected(kin):
    tip_x = kin.fk(HOME).xyz[0]
    env = _env(kin, workspace={"x": (-0.5, tip_x - 0.05), "y": (-0.5, 0.5), "z": (-0.5, 0.5)})
    with pytest.raises(SafetyViolation, match="workspace") as ei:
        env.check_path([HOME])
    assert ei.value.waypoint_index == 0


def test_joint_limit_rejected(kin):
    env = _env(kin)
    bad = {**HOME, "elbow_flex": 120.0}
    with pytest.raises(SafetyViolation, match="elbow_flex"):
        env.check_joints(bad)
    with pytest.raises(SafetyViolation, match="elbow_flex") as ei:
        env.check_path([HOME, bad])
    assert ei.value.waypoint_index == 1


def test_fk_points_are_arrays(kin):
    assert all(isinstance(p, np.ndarray) for p in kin.fk_points(HOME).values())


@pytest.mark.parametrize("speed", [-60.0, 0.0, float("inf"), float("nan")])
def test_plan_rejects_bad_speed(kin, speed):
    with pytest.raises(ValueError):
        _env(kin).plan(HOME, {**HOME, "shoulder_pan": 90.0}, speed)


@pytest.mark.parametrize("tick", [0.0, -0.02])
def test_plan_rejects_bad_tick(kin, tick):
    with pytest.raises(ValueError):
        _env(kin).plan(HOME, {**HOME, "shoulder_pan": 90.0}, 60.0, tick_s=tick)


def test_plan_clamps_speed_to_config_cap(kin):
    env = _env(kin, max_joint_speed_dps=30.0)
    wps = env.plan(HOME, {**HOME, "shoulder_pan": 90.0}, 600.0, tick_s=0.02)
    assert len(wps) >= 150  # 90 deg at 30 dps, 0.6 deg per tick


def test_elbow_housing_clearance_rejected(kin):
    elbow_z = kin.fk_points(HOME)["elbow"][2]
    tip_z = kin.fk_points(HOME)["gripper_tip"][2]
    table_z = elbow_z - 0.01 - 0.02  # elbow sits margin + 2 cm above the table
    assert tip_z > table_z + 0.01
    with pytest.raises(SafetyViolation, match="elbow") as ei:
        _env(kin, table_z=table_z).check_path([HOME])
    assert "table" in ei.value.reason


def test_partial_goal_merged_with_start(kin):
    wps = _env(kin).plan(HOME, {"shoulder_pan": 10.0}, 60.0)
    assert wps[-1] == {**HOME, "shoulder_pan": 10.0}


def test_missing_arm_joint_is_violation_not_keyerror(kin):
    partial = {k: v for k, v in HOME.items() if k != "wrist_flex"}
    with pytest.raises(SafetyViolation, match="missing joint wrist_flex") as ei:
        _env(kin).check_path([HOME, partial])
    assert ei.value.waypoint_index == 1


def test_example_config_home_inside_envelope(kin):
    from pathlib import Path

    from orah.config import load_config
    from orah.kinematics import urdf_joint_limits

    cfg = load_config(Path(__file__).parent.parent / "examples" / "config.example.yaml").robot
    env = Envelope(cfg, kin, {**urdf_joint_limits(), "gripper": (0.0, 100.0)})
    env.check_joints(cfg.home)
    env.check_path(env.plan(cfg.home, cfg.home, cfg.max_joint_speed_dps))


# ---- out-of-envelope recovery (R18) ----------------------------------------------------------

OUTSIDE = {**HOME, "elbow_flex": 99.0}  # 2.2 deg past the elbow limit, otherwise fine


def test_violation_zero_inside_and_names_worst(kin):
    env = _env(kin)
    assert env.violation(HOME) == (0.0, "")
    v, desc = env.violation(OUTSIDE)
    assert v == pytest.approx(2.2 / 10)
    assert desc == "elbow_flex 99.0 > 96.8"


def test_violation_table_and_box_normalised(kin):
    down = {**HOME, "wrist_flex": 60.0}  # tip points down, about 14 cm below the wrist
    pts = kin.fk_points(down)
    tip_z = pts["gripper_tip"][2]
    assert min(pts["elbow"][2], pts["wrist"][2]) > tip_z + 0.05  # only the tip can violate
    v, desc = _env(kin, table_z=tip_z).violation(down)  # tip 1 cm (the margin) below its limit
    assert v == pytest.approx(1.0, abs=1e-6)
    assert desc.startswith("gripper_tip z")
    tip_x = kin.fk(HOME).xyz[0]
    box = {"x": (-0.5, tip_x - 0.02), "y": (-0.5, 0.5), "z": (-0.5, 0.5)}
    v, desc = _env(kin, workspace=box).violation(HOME)
    assert v == pytest.approx(2.0, abs=1e-6)
    assert desc.startswith("gripper_tip x")


def test_strict_rule_kept_when_start_inside(kin):
    env = _env(kin)
    goal = {**HOME, "shoulder_lift": 60.0, "elbow_flex": 60.0, "wrist_flex": 40.0}
    with pytest.raises(SafetyViolation, match="table"):
        env.check_path(env.plan(HOME, goal, 60.0), start=HOME)


def test_recovery_path_improving_into_envelope_allowed(kin):
    env = _env(kin)
    wps = env.plan(OUTSIDE, HOME, 60.0)
    with pytest.raises(SafetyViolation):
        env.check_path(wps[:1])  # the strict rule alone rejects the first waypoint
    env.check_path(wps, start=OUTSIDE)


def test_recovery_path_not_reaching_envelope_rejected(kin):
    env = _env(kin)
    goal = {**OUTSIDE, "elbow_flex": 98.0}
    with pytest.raises(SafetyViolation, match="outside the safe envelope") as ei:
        env.check_path(env.plan(OUTSIDE, goal, 60.0), start=OUTSIDE)
    assert "elbow_flex 99.0 > 96.8" in ei.value.reason
    assert "home()" in ei.value.reason


def test_recovery_path_getting_worse_midway_rejected(kin):
    env = _env(kin)
    start = {**HOME, "shoulder_lift": -100.0, "elbow_flex": 99.0}
    goal = {**HOME, "shoulder_lift": 90.0, "elbow_flex": 90.0}
    wps = env.plan(start, goal, 60.0)
    vs = [env.violation(w)[0] for w in wps]
    assert vs[-1] == 0.0 and max(vs) > env.violation(start)[0]  # ends inside, worse midway
    with pytest.raises(SafetyViolation, match="outside the safe envelope"):
        env.check_path(wps, start=start)


def test_recovery_leaving_envelope_again_rejected(kin):
    env = _env(kin)
    inside = {**HOME, "elbow_flex": 96.0}
    wps = [inside, OUTSIDE]  # reaches 0, then violates again although never above the start
    with pytest.raises(SafetyViolation):
        env.check_path(wps, start={**HOME, "elbow_flex": 99.5})


def test_gripper_only_path_allowed_from_outside(kin):
    env = _env(kin)
    wps = env.plan(OUTSIDE, {"gripper": 50.0}, 60.0)
    env.check_path(wps, start=OUTSIDE)
    with pytest.raises(SafetyViolation):
        env.check_path(wps)  # without the start the strict rule applies


def test_recovery_bypass_regression_new_table_collision_rejected(kin):
    """A large harmless deficit (tip outside the box) must not pay for a new table collision."""
    from pathlib import Path

    from orah.config import load_config
    from orah.kinematics import urdf_joint_limits

    cfg = load_config(Path(__file__).parent.parent / "examples" / "config.example.yaml").robot
    old_box = {"x": (0.10, 0.40), "y": (-0.25, 0.25), "z": (0.0, 0.30)}  # found with this box
    cfg = RobotCfg.model_validate({**cfg.model_dump(), "workspace": old_box})
    env = Envelope(cfg, kin, {**urdf_joint_limits(), "gripper": (0.0, 100.0)})
    start = {"shoulder_pan": 56.4, "shoulder_lift": 54.6, "elbow_flex": 58.2,
             "wrist_flex": 81.3, "wrist_roll": 96.7, "gripper": 0.0}
    goal = {"shoulder_pan": 55.2, "shoulder_lift": -81.1, "elbow_flex": 55.7,
            "wrist_flex": 40.8, "wrist_roll": 105.4, "gripper": 0.0}
    wps = env.plan(start, goal, 15.0, tick_s=0.02)
    assert env.violation(goal)[0] == 0.0
    assert min(kin.fk_points(w)["gripper_tip"][2] for w in wps) < 0.0  # the path hits the table
    with pytest.raises(SafetyViolation, match="gripper_tip z"):
        env.check_path(wps, start=start)


def test_recovery_terms_checked_separately(kin):
    """A term clean at the start may not become violated, even by less than the start's worst."""
    start = OUTSIDE  # only the elbow joint term is violated (0.22)
    side = {**HOME, "elbow_flex": 98.0, "shoulder_pan": -10.0}  # tip swings to +y
    tip_y = kin.fk(side).xyz[1]
    env = _env(kin, workspace={"x": (-0.5, 0.5), "y": (-0.5, tip_y - 0.001), "z": (-0.5, 0.5)})
    assert env.violation(start) == pytest.approx((0.22, "elbow_flex 99.0 > 96.8"))
    v_side, _ = env.violation(side)
    assert 0 < v_side < env.violation(start)[0]  # the max-only rule would accept this path
    with pytest.raises(SafetyViolation, match="gripper_tip y") as ei:
        env.check_path([side, HOME], start=start)
    assert ei.value.waypoint_index == 0


def _tip_steps(kin, start, wps, tick_s):
    seq = [start, *wps]
    tips = [np.asarray(kin.fk_points(w)["gripper_tip"]) for w in seq]
    return [float(np.linalg.norm(b - a)) / tick_s for a, b in itertools.pairwise(tips)]


def test_plan_caps_tip_speed(kin):
    start = HOME
    goal = {**HOME, "shoulder_pan": 90.0}
    cap = 0.05
    base = _env(kin, max_ee_speed_mps=1e6).plan(start, goal, 60.0, tick_s=0.02)
    assert max(_tip_steps(kin, start, base, 0.02)) > cap  # the cap must bite here
    wps = _env(kin, max_ee_speed_mps=cap).plan(start, goal, 60.0, tick_s=0.02)
    assert len(wps) > len(base)
    assert max(_tip_steps(kin, start, wps, 0.02)) <= cap + 1e-9


def test_plan_tip_cap_inactive_when_slow(kin):
    goal = {**HOME, "wrist_roll": 90.0}
    capped = _env(kin, max_ee_speed_mps=0.10).plan(HOME, goal, 60.0, tick_s=0.02)
    free = _env(kin, max_ee_speed_mps=1e6).plan(HOME, goal, 60.0, tick_s=0.02)
    assert len(capped) == len(free) >= 75


def test_plan_tip_cap_ends_at_goal(kin):
    goal = {**HOME, "shoulder_pan": 90.0}
    wps = _env(kin, max_ee_speed_mps=0.05).plan(HOME, goal, 60.0, tick_s=0.02)
    assert wps[-1] == goal
    assert wps[0] != HOME


def test_plan_ee_speed_scale_scales_tip_cap(kin):
    goal = {**HOME, "shoulder_pan": 90.0}
    env = _env(kin, max_ee_speed_mps=0.05)
    full = env.plan(HOME, goal, 60.0, tick_s=0.02)
    half = env.plan(HOME, goal, 60.0, tick_s=0.02, ee_speed_scale=0.5)
    assert len(half) == pytest.approx(2 * len(full), abs=2)
    assert max(_tip_steps(kin, HOME, half, 0.02)) <= 0.025 + 1e-9


# ---- workspace sector around the turning axis ---------------------------------------------

BOX = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)}
SECTOR = {"radius": (0.05, 0.45), "angle": (-60.0, 60.0), "z": (-0.5, 0.5)}
TURNED_LEFT = {**HOME, "shoulder_pan": -70.0}  # a negative pan swings the arm to +y (left)


def _polar(kin, j):
    x, y, z = kin.fk(j).xyz
    dx = x - PAN_AXIS_X_M
    return float(np.hypot(dx, y)), float(np.degrees(np.arctan2(y, dx))), z


def test_tip_inside_box_but_outside_sector_rejected(kin):
    _, a, _ = _polar(kin, TURNED_LEFT)
    assert a == pytest.approx(70.0, abs=1.0)  # 10 deg left of the sector
    _env(kin, workspace=BOX).check_path([TURNED_LEFT])  # the box allows it
    with pytest.raises(SafetyViolation, match="angle .* outside workspace sector") as ei:
        _env(kin, workspace=SECTOR).check_path([HOME, TURNED_LEFT])
    assert ei.value.waypoint_index == 1


@pytest.mark.parametrize("edge", ["min", "max"])
def test_sector_radius_rejected_on_both_sides(kin, edge):
    r, _, _ = _polar(kin, HOME)
    radius = (r + 0.01, 0.45) if edge == "min" else (0.05, r - 0.01)
    with pytest.raises(SafetyViolation, match="radius .* outside workspace sector"):
        _env(kin, workspace={**SECTOR, "radius": radius}).check_path([HOME])


def test_sector_height_rejected(kin):
    z = kin.fk(HOME).xyz[2]
    with pytest.raises(SafetyViolation, match="z .* outside workspace sector"):
        _env(kin, workspace={**SECTOR, "z": (z + 0.01, 0.5)}).check_path([HOME])


def test_sector_deficits_are_metres_outside(kin):
    r, a, _ = _polar(kin, TURNED_LEFT)
    v, desc = _env(kin, workspace={**SECTOR, "radius": (0.05, r - 0.02)}).violation(HOME)
    r_home = _polar(kin, HOME)[0]
    assert v == pytest.approx((r_home - (r - 0.02)) / 0.01, abs=1e-6)
    assert desc.startswith("gripper_tip radius")
    v, desc = _env(kin, workspace=SECTOR).violation(TURNED_LEFT)
    assert v == pytest.approx(r * np.radians(a - 60.0) / 0.01, abs=1e-6)  # arc length outside
    assert desc.startswith("gripper_tip angle")


def test_sector_angle_wraps_at_180():
    ws = RobotCfg.model_validate({**_cfg().model_dump(),
                                  "workspace": {**SECTOR, "angle": (170.0, 180.0)}}).workspace

    def angle_deficit(deg):
        a = np.radians(deg)
        tip = (PAN_AXIS_X_M + 0.2 * np.cos(a), 0.2 * np.sin(a), 0.1)
        return next(d for k, d, *_ in workspace_terms(ws, tip) if k == "angle")

    assert angle_deficit(175.0) == 0.0
    assert angle_deficit(-179.0) == pytest.approx(0.2 * np.radians(1.0))  # 1 deg past 180, not 349
    assert angle_deficit(0.0) == pytest.approx(0.2 * np.radians(170.0))


def test_recovery_from_outside_the_sector_back_in_allowed(kin):
    env = _env(kin, workspace=SECTOR)
    assert env.violation(TURNED_LEFT)[1].startswith("gripper_tip angle")
    env.check_path(env.plan(TURNED_LEFT, HOME, 60.0), start=TURNED_LEFT)
    with pytest.raises(SafetyViolation, match="angle"):  # turning further left makes it worse
        env.check_path(env.plan(TURNED_LEFT, {**HOME, "shoulder_pan": -80.0}, 60.0),
                       start=TURNED_LEFT)


def test_sector_without_z_measures_reach_in_3d(kin):
    flat, _, z = _polar(kin, HOME)
    reach = float(np.hypot(flat, z))
    assert z > 0.02  # HOME is well above the table, so 3D reach and flat distance differ
    between = (flat + reach) / 2  # inside a horizontal limit, outside a 3D one
    no_z = {"radius": (0.05, between), "angle": (-60.0, 60.0)}
    with pytest.raises(SafetyViolation, match="radius .* outside workspace sector"):
        _env(kin, workspace=no_z).check_path([HOME])
    _env(kin, workspace={**no_z, "z": (-0.5, 0.5)}).check_path([HOME])  # the cylinder form allows it
