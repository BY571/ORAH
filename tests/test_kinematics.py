import numpy as np
import pytest

from orah.kinematics import (
    ARM_JOINTS,
    IKError,
    Kinematics,
    Pose,
    fallback_pan_deg,
    urdf_joint_limits,
)

HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -90.0,
    "elbow_flex": 90.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
}
CONFIGS = [
    [0, -60, 60, 0, 0],
    [20, -30, 40, 20, 0],
    [-30, -50, 70, 30, 10],
    [10, -20, 20, 60, 0],
    [0, 0, 60, 60, 0],
]


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def _q(v):
    return dict(zip(ARM_JOINTS, map(float, v), strict=True))


def test_fk_known_home_pose(kin):
    xyz = kin.fk(_q([0, -90, 90, 0, 0])).xyz
    assert np.allclose(xyz, (0.251, 0.0, 0.142), atol=2e-3)


def test_fk_points_keys_and_chain(kin):
    pts = kin.fk_points(_q([0, 0, 0, 0, 0]))
    assert set(pts) == {"elbow", "wrist", "gripper_tip"}
    assert pts["elbow"][0] < pts["wrist"][0] < pts["gripper_tip"][0]  # arm stretched forward


@pytest.mark.parametrize("q", CONFIGS)
def test_fk_ik_roundtrip_position_only(kin, q):
    want = kin.fk(_q(q))
    assert want.rpy is not None
    sol = kin.ik(Pose(want.xyz, None), seed=HOME)
    assert np.allclose(kin.fk(sol).xyz, want.xyz, atol=0.005)


def test_ik_keeps_gripper_from_seed(kin):
    want = kin.fk(_q(CONFIGS[0]))
    sol = kin.ik(Pose(want.xyz), seed={**HOME, "gripper": 42.0})
    assert sol["gripper"] == 42.0


def test_ik_with_orientation_runs(kin):
    want = kin.fk(_q(CONFIGS[0]))
    sol = kin.ik(want, seed=HOME)
    assert np.allclose(kin.fk(sol).xyz, want.xyz, atol=0.005)


def test_ik_unreachable_raises(kin):
    with pytest.raises(IKError):
        kin.ik(Pose((1.0, 0.0, 0.1)), seed=HOME)


@pytest.mark.parametrize("target", [(0.1, 0.0, 0.02), (0.2, 0.05, 0.1), (0.15, -0.05, 0.05)])
def test_position_only_ik_keeps_wrist_roll(kin, target):
    seed = {**HOME, "wrist_roll": 12.0}
    sol = kin.ik(Pose(target), seed=seed)
    assert sol["wrist_roll"] == 12.0
    assert np.linalg.norm(np.array(kin.fk(sol).xyz) - target) <= 0.005


ARM_LIMITS = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-96.8, 96.8),
    "wrist_flex": (-80.0, 80.0),
    "wrist_roll": (-157.0, 162.0),
}


def test_ik_limits_skip_candidate_outside_limits(kin):
    target = kin.fk(_q([0, 0, 60, 60, 0])).xyz
    unconstrained = kin.ik(Pose(target), seed=HOME)
    assert unconstrained["wrist_flex"] > 80.0  # the seed candidate really violates the limit
    sol = kin.ik(Pose(target), seed=HOME, limits=ARM_LIMITS)
    for name, (lo, hi) in ARM_LIMITS.items():
        assert lo <= sol[name] <= hi, name
    assert np.linalg.norm(np.array(kin.fk(sol).xyz) - target) <= 0.005


def test_ik_limits_no_candidate_within_raises(kin):
    target = kin.fk(_q(CONFIGS[0])).xyz
    kin.ik(Pose(target), seed=HOME)  # reachable without limits
    with pytest.raises(IKError, match="limits"):
        kin.ik(Pose(target), seed=HOME, limits={**ARM_LIMITS, "shoulder_pan": (50.0, 60.0)})


@pytest.mark.parametrize("pan", [-60.0, -25.0, 0.0, 30.0, 75.0])
@pytest.mark.parametrize("posture", [(-60, 60, 0), (20, 60, 20)])
def test_fallback_pan_points_at_target(kin, pan, posture):
    xyz = kin.fk(_q([pan, *posture, 0])).xyz
    assert fallback_pan_deg(xyz) == pytest.approx(pan, abs=0.1)


def test_urdf_joint_limits_in_degrees():
    lim = urdf_joint_limits()
    assert set(lim) == set(ARM_JOINTS)
    assert lim["elbow_flex"] == pytest.approx((-96.83, 96.83), abs=0.01)
    assert lim["shoulder_pan"] == pytest.approx((-110.0, 110.0), abs=0.01)
