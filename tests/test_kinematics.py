import numpy as np
import pytest

from orah.kinematics import ARM_JOINTS, IKError, Kinematics, Pose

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
