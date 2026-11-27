import numpy as np
import pytest

from orah.backends import make_arm, make_camera
from orah.backends.base import CameraError
from orah.backends.fake import FakeArm, FakeCamera
from orah.config import CameraCfg, RobotCfg


def test_fake_arm_write_then_read():
    arm = FakeArm()
    arm.connect()
    arm.write_joints({"shoulder_pan": 12.5})
    assert arm.read_joints()["shoulder_pan"] == 12.5
    assert arm.history == [{"shoulder_pan": 12.5}]
    arm.set_torque(True)
    assert arm.torque is True
    assert set(arm.joint_limits()) == set(arm.read_joints())


def test_fake_arm_connect_failure_raises_connectionerror():
    with pytest.raises(ConnectionError):
        FakeArm(fail_connect=True).connect()


def test_fake_camera_shape_and_dtype():
    cam = FakeCamera("wrist")
    cam.open()
    a, b = cam.grab(), cam.grab()
    assert a.shape == (480, 640, 3) and a.dtype == np.uint8
    assert not np.array_equal(a, b)  # frame counter differs
    cam2 = FakeCamera("wrist")
    cam2.open()
    assert np.array_equal(cam2.grab(), a)  # deterministic


def test_fake_camera_fails_after_n():
    cam = FakeCamera("top", fail_after=2)
    cam.open()
    cam.grab()
    cam.grab()
    with pytest.raises(CameraError):
        cam.grab()


def test_factory_returns_fakes_for_fake_backend():
    robot = RobotCfg(
        backend="fake", port="x", robot_id="r",
        workspace={"x": (0, 1), "y": (-1, 1), "z": (0, 1)},
        home={"shoulder_pan": 0.0},
    )
    assert isinstance(make_arm(robot), FakeArm)
    cam = make_camera("top", CameraCfg(backend="fake", device="0"))
    assert isinstance(cam, FakeCamera)
    cam.open()
    assert cam.grab().shape == (480, 640, 3)


def test_fake_arm_unknown_joint_raises_and_does_not_clamp():
    arm = FakeArm()
    arm.connect()
    with pytest.raises(ValueError):
        arm.write_joints({"shoulder_pann": 1.0})
    assert "shoulder_pann" not in arm.read_joints() and arm.history == []
    arm.write_joints({"shoulder_pan": 1e6})  # out of limits is stored, not clamped
    assert arm.read_joints()["shoulder_pan"] == 1e6


def test_fake_arm_requires_connection():
    arm = FakeArm()
    for call in (arm.read_joints, lambda: arm.write_joints({}), lambda: arm.set_torque(True)):
        with pytest.raises(ConnectionError):
            call()


def test_fake_camera_open_failure_and_grab_before_open():
    with pytest.raises(CameraError):
        FakeCamera("a", fail_open=True).open()
    with pytest.raises(CameraError):
        FakeCamera("a").grab()
