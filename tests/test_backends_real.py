from types import SimpleNamespace
from typing import ClassVar

import cv2
import numpy as np
import pytest

from orah.backends import lerobot_arm
from orah.backends.base import CameraError
from orah.backends.lerobot_arm import JOINTS, LeRobotArm
from orah.backends.opencv_camera import OpenCVCamera
from orah.config import CameraCfg, RobotCfg

ROBOT = {
    "backend": "lerobot",
    "port": "/dev/ttyFAKE",
    "robot_id": "r1",
    "workspace": {"x": (0, 1), "y": (-1, 1), "z": (0, 1)},
    "home": {j: 0.0 for j in JOINTS},
}


class FakeBus:
    motors: ClassVar = {j: SimpleNamespace(model="sts3215") for j in JOINTS}

    def __init__(self):
        self.writes = []
        self.torque = None

    def resolution(self, model):
        return 4096

    def sync_read(self, reg):
        return {j: 10.0 for j in JOINTS}

    def sync_write(self, reg, vals):
        self.writes.append((reg, vals))

    def enable_torque(self):
        self.torque = True

    def disable_torque(self):
        self.torque = False


class FakeSO:
    last = None
    calibrated = True
    has_cal = True
    connect_exc = None

    def __init__(self, config):
        FakeSO.last = self
        self.config = config
        self.bus = FakeBus()
        cal = SimpleNamespace(range_min=1000, range_max=3000)
        self.calibration = {j: cal for j in JOINTS} if self.has_cal else {}
        self.is_connected = False
        self.connect_args = None
        self.sent = None

    @property
    def is_calibrated(self):
        return self.calibrated

    def connect(self, calibrate=True):
        if self.connect_exc:
            raise self.connect_exc
        self.connect_args = calibrate
        self.is_connected = True

    def disconnect(self):
        self.is_connected = False

    def get_observation(self):
        return {f"{j}.pos": 1.5 for j in JOINTS} | {"cam": np.zeros(1)}

    def send_action(self, a):
        self.sent = a
        return a


@pytest.fixture
def so(monkeypatch):
    monkeypatch.setattr(lerobot_arm, "SOFollower", FakeSO)
    monkeypatch.setattr(FakeSO, "calibrated", True)
    monkeypatch.setattr(FakeSO, "has_cal", True)
    monkeypatch.setattr(FakeSO, "connect_exc", None)
    return FakeSO


def make_arm():
    return LeRobotArm(RobotCfg(**ROBOT))


def test_config_passed_to_lerobot(so):
    make_arm()
    c = so.last.config
    assert (c.port, c.id, c.use_degrees, c.cameras) == ("/dev/ttyFAKE", "r1", True, {})


def test_connect_without_calibrating_and_key_mapping(so):
    arm = make_arm()
    arm.connect()
    assert so.last.connect_args is False
    assert arm.read_joints() == {j: 1.5 for j in JOINTS}  # camera key dropped, ".pos" stripped
    arm.write_joints({"elbow_flex": 3})
    assert so.last.sent == {"elbow_flex.pos": 3.0}


def test_not_calibrated_after_connect_points_to_setup(so, monkeypatch):
    monkeypatch.setattr(so, "calibrated", False)
    arm = make_arm()
    with pytest.raises(ConnectionError, match="orah setup"):
        arm.connect()
    assert not so.last.is_connected


def test_no_calibration_file_points_to_setup(so, monkeypatch):
    monkeypatch.setattr(so, "has_cal", False)
    arm = make_arm()
    with pytest.raises(ConnectionError, match="orah setup"):
        arm.connect()
    assert so.last.connect_args is None  # never touched the port


def test_busy_port_names_port(so, monkeypatch):
    monkeypatch.setattr(so, "connect_exc", OSError("busy"))
    with pytest.raises(ConnectionError, match="/dev/ttyFAKE"):
        make_arm().connect()


def test_joint_limits_degrees_and_gripper(so):
    lim = make_arm().joint_limits()
    assert lim["gripper"] == (0.0, 100.0)
    expected = 1000 * 360 / 4095  # (3000-2000) * 360 / 4095
    assert lim["elbow_flex"] == pytest.approx((-expected, expected))
    assert set(lim) == set(JOINTS)


def test_torque_on_aligns_goal_first(so):
    arm = make_arm()
    arm.set_torque(True)
    bus = so.last.bus
    assert bus.torque is True
    assert bus.writes == [("Goal_Position", {j: 10.0 for j in JOINTS})]
    arm.set_torque(False)
    assert bus.torque is False


# ---- OpenCV camera (cv2.VideoCapture mocked) ----


class FakeCap:
    instances: ClassVar[list] = []
    plan: ClassVar[
        list
    ] = []  # per-instance list of frames (None = read failure); popped at construction

    def __init__(self, device, api):
        self.device, self.api = device, api
        self.frames = FakeCap.plan.pop(0) if FakeCap.plan else [None]
        self.props = {}
        self.released = False
        FakeCap.instances.append(self)

    def isOpened(self):
        return self.frames is not False

    def set(self, k, v):
        self.props[k] = v

    def read(self):
        f = self.frames.pop(0) if self.frames else None
        return (f is not None), f

    def release(self):
        self.released = True


@pytest.fixture
def cap(monkeypatch):
    FakeCap.instances, FakeCap.plan = [], []
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    return FakeCap


def cam(rotation=0, device="/dev/video0"):
    return OpenCVCamera("wrist", CameraCfg(backend="opencv", device=device, rotation=rotation))


def bgr_frame():
    f = np.zeros((2, 3, 3), np.uint8)
    f[0, 0] = (255, 0, 0)  # BGR blue
    return f


def test_bgr_to_rgb_and_open_props(cap):
    cap.plan = [[bgr_frame()]]
    c = cam()
    c.open()
    out = c.grab()
    assert tuple(out[0, 0]) == (0, 0, 255)
    assert out.shape == (2, 3, 3) and out.dtype == np.uint8
    inst = cap.instances[0]
    assert inst.api == cv2.CAP_V4L2
    assert inst.props[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert inst.props[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(*"MJPG")


@pytest.mark.parametrize("rot,shape", [(0, (2, 3)), (90, (3, 2)), (180, (2, 3)), (-90, (3, 2))])
def test_rotation(cap, rot, shape):
    cap.plan = [[bgr_frame()]]
    c = cam(rot)
    c.open()
    out = c.grab()
    assert out.shape[:2] == shape
    corner = {0: (0, 0), 90: (0, 1), 180: (1, 2), -90: (2, 0)}[rot]
    assert tuple(out[corner]) == (0, 0, 255)


def test_reopen_once_then_succeeds(cap):
    cap.plan = [[None], [bgr_frame()]]
    c = cam()
    c.open()
    assert tuple(c.grab()[0, 0]) == (0, 0, 255)
    assert len(cap.instances) == 2 and cap.instances[0].released


def test_reopen_once_then_camera_error(cap):
    cap.plan = [[None], [None]]
    c = cam()
    c.open()
    with pytest.raises(CameraError, match="wrist"):
        c.grab()
    assert len(cap.instances) == 2


def test_open_failure_raises(cap):
    cap.plan = [False]
    with pytest.raises(CameraError, match="/dev/video0"):
        cam().open()


def test_grab_before_open_tries_open_once(cap):
    cap.plan = [[bgr_frame()]]
    assert cam().grab().shape == (2, 3, 3)


# ---- hardware ----


@pytest.mark.hardware
def test_real_arm_reads_six_joints():
    import os
    from pathlib import Path

    from orah.config import load_config

    path = os.environ.get("ORAH_CONFIG")
    cfg = load_config(Path(path) if path else None)
    arm = LeRobotArm(cfg.robot)
    arm.connect()
    try:
        joints = arm.read_joints()
        assert set(joints) == set(JOINTS)
        assert set(arm.joint_limits()) == set(JOINTS)
    finally:
        arm.disconnect()


@pytest.mark.hardware
def test_real_camera_grab():
    import os
    from pathlib import Path

    from orah.config import load_config

    path = os.environ.get("ORAH_CONFIG")
    cfg = load_config(Path(path) if path else None)
    name, ccfg = next(iter(cfg.cameras.items()))
    c = OpenCVCamera(name, ccfg)
    c.open()
    try:
        frame = c.grab()
        assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8
    finally:
        c.close()
