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

    def __init__(self, log):
        self.writes = []
        self.torque = None
        self.log = log
        self.is_connected = False

    def connect(self):
        if FakeSO.connect_exc:
            raise FakeSO.connect_exc
        self.is_connected = True
        self.log.append("bus.connect")

    def resolution(self, model):
        return 4096

    def sync_read(self, reg, motors=None):
        return {j: 10.0 for j in (motors or JOINTS)}

    def sync_write(self, reg, vals):
        self.writes.append((reg, vals))
        self.log.append(f"write {reg}")

    def enable_torque(self, motors=None):
        self.torque = True
        self.log.append("torque on")

    def disable_torque(self, motors=None):
        self.torque = False
        self.log.append("torque off")


class FakeSO:
    last = None
    calibrated = True
    has_cal = True
    connect_exc = None
    configure_exc = None

    def __init__(self, config):
        FakeSO.last = self
        self.config = config
        self.log = []
        self.bus = FakeBus(self.log)
        cal = SimpleNamespace(range_min=1000, range_max=3000)
        self.calibration = {j: cal for j in JOINTS} if self.has_cal else {}
        self.connect_args = None
        self.sent = None

    @property
    def is_connected(self):
        return self.bus.is_connected

    @property
    def is_calibrated(self):
        return self.calibrated

    def configure(self):
        # mirrors SOFollower.configure: torque_disabled() re-enables torque on exit
        self.bus.disable_torque()
        self.log.append("configure")
        if FakeSO.configure_exc:
            raise FakeSO.configure_exc
        self.bus.enable_torque()

    def disconnect(self):
        self.bus.is_connected = False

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
    monkeypatch.setattr(FakeSO, "configure_exc", None)
    return FakeSO


def make_arm():
    return LeRobotArm(RobotCfg(**ROBOT))


def test_config_passed_to_lerobot(so):
    make_arm()
    c = so.last.config
    assert (c.port, c.id, c.use_degrees, c.cameras) == ("/dev/ttyFAKE", "r1", True, {})


def test_disconnect_leaves_torque_on_so_the_arm_holds(so):
    # lerobot defaults disable_torque_on_disconnect=True, which drops the arm on daemon exit
    make_arm()
    assert so.last.config.disable_torque_on_disconnect is False


def test_connect_without_calibrating_and_key_mapping(so):
    arm = make_arm()
    arm.connect()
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
    assert "bus.connect" not in so.last.log  # never touched the port


@pytest.mark.parametrize("exc", [OSError("busy"), RuntimeError("handshake"), ConnectionError("x")])
def test_bus_connect_errors_name_port(so, monkeypatch, exc):
    monkeypatch.setattr(so, "connect_exc", exc)
    with pytest.raises(ConnectionError, match="/dev/ttyFAKE"):
        make_arm().connect()


@pytest.mark.parametrize("exc", [OSError("io"), RuntimeError("cfg"), ConnectionError("x")])
def test_configure_errors_name_port_and_disconnect(so, monkeypatch, exc):
    monkeypatch.setattr(so, "configure_exc", exc)
    arm = make_arm()
    with pytest.raises(ConnectionError, match="/dev/ttyFAKE"):
        arm.connect()
    assert not so.last.is_connected


def test_connect_aligns_goal_before_any_torque_enable(so):
    make_arm().connect()
    log = so.last.log
    assert log.index("write Goal_Position") < log.index("configure")
    assert "torque on" not in log[: log.index("write Goal_Position")]
    assert log[-1] == "torque on"  # ends holding with torque on
    assert so.last.bus.writes[0] == ("Goal_Position", {j: 10.0 for j in JOINTS})


def test_read_joints_missing_joint_raises(so, monkeypatch):
    arm = make_arm()
    arm.connect()
    monkeypatch.setattr(so.last, "get_observation", lambda: {f"{j}.pos": 1.0 for j in JOINTS[:-1]})
    with pytest.raises(RuntimeError, match="gripper"):
        arm.read_joints()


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


def test_torque_on_with_gripper_goal_keeps_the_grasp(so):
    # the gripper blocked on an object reads 10 while commanded 0: aligning it to the read
    # would loosen the grasp, so only the arm joints are aligned to present
    arm = make_arm()
    arm.set_torque(True, gripper_goal=0.0)
    bus = so.last.bus
    arm_joints = {j: 10.0 for j in JOINTS if j != "gripper"}
    assert bus.writes == [("Goal_Position", {**arm_joints, "gripper": 0.0})]
    assert so.last.log[-1] == "torque on"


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
        if FakeCap.set_exc:
            raise FakeCap.set_exc
        self.props[k] = v

    def get(self, k):
        if FakeCap.size_override and k in FakeCap.size_override:
            return FakeCap.size_override[k]
        return self.props.get(k, 0)

    def read(self):
        f = self.frames.pop(0) if self.frames else None
        return (f is not None), f

    def release(self):
        self.released = True


@pytest.fixture
def cap(monkeypatch):
    FakeCap.instances, FakeCap.plan = [], []
    FakeCap.set_exc = FakeCap.size_override = None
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


def test_set_failure_releases_capture(cap):
    cap.plan = [[bgr_frame()]]
    cap.set_exc = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        cam().open()
    assert cap.instances[0].released


def test_size_mismatch_raises_and_releases(cap):
    cap.size_override = {cv2.CAP_PROP_FRAME_WIDTH: 320, cv2.CAP_PROP_FRAME_HEIGHT: 240}
    cap.plan = [[bgr_frame()]]
    with pytest.raises(CameraError, match="wrist.*320x240"):
        cam().open()
    assert cap.instances[0].released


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
