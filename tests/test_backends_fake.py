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
    assert np.array_equal(FakeCamera("wrist").grab(), a)  # deterministic


def test_fake_camera_fails_after_n():
    cam = FakeCamera("top", fail_after=2)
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
    assert cam.grab().shape == (480, 640, 3)
