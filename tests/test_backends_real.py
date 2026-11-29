import threading
import time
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


def test_joint_offsets_shift_reads_writes_and_limits(so):
    """A joint whose zero sits off the URDF's: reads, limits and writes all move by the offset,
    so a goal read back and written again lands where it was."""
    arm = LeRobotArm(RobotCfg(**ROBOT, joint_offsets={"shoulder_lift": -6.9}))
    arm.connect()
    j = arm.read_joints()
    assert j["shoulder_lift"] == pytest.approx(1.5 - 6.9)
    assert j["elbow_flex"] == 1.5  # joints without an offset are untouched
    arm.write_joints(j)
    assert so.last.sent["shoulder_lift.pos"] == pytest.approx(1.5)
    assert so.last.sent["elbow_flex.pos"] == 1.5
    lim, plain = arm.joint_limits()["shoulder_lift"], make_arm().joint_limits()["shoulder_lift"]
    assert lim == pytest.approx((plain[0] - 6.9, plain[1] - 6.9))


@pytest.mark.parametrize("bad", [{"gripper": 2.0}, {"nose": 1.0}, {"elbow_flex": 30.0}])
def test_joint_offsets_are_validated(bad):
    with pytest.raises(ValueError):
        RobotCfg(**ROBOT, joint_offsets=bad)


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
        # a live stream: the last planned frame repeats (None = the device keeps failing)
        time.sleep(0.002)
        f = self.frames.pop(0) if len(self.frames) > 1 else (self.frames or [None])[0]
        return (f is not None), f

    def release(self):
        self.released = True


@pytest.fixture
def cap(monkeypatch):
    FakeCap.instances, FakeCap.plan = [], []
    FakeCap.set_exc = FakeCap.size_override = None
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(OpenCVCamera, "FRESH_TIMEOUT_S", 0.2)
    monkeypatch.setattr(OpenCVCamera, "FIRST_FRAME_TIMEOUT_S", 0.3)
    yield FakeCap
    for c in _OPENED:  # stop every reader thread a test left running
        c.close()
    _OPENED.clear()


class StreamCap:
    """A V4L2 capture: frames arrive at `fps` from open into a driver queue of BUFFERSIZE
    (default 4); when full, new frames are dropped; read() returns the oldest queued one.
    Frame k carries k in pixel (0, 0, 0); `produced[k]` is when the camera captured it."""

    FPS = 50.0
    last = None

    def __init__(self, device, api):
        self.t0 = time.monotonic()
        self.bufsize = 4
        self.queue: list[int] = []
        self.next_k = 0  # next frame the camera produces
        self.produced: dict[int, float] = {}
        self.props = {}
        self.released = False
        StreamCap.last = self

    def isOpened(self):
        return True

    def set(self, k, v):
        self.props[k] = v
        if k == cv2.CAP_PROP_BUFFERSIZE:
            self.bufsize = int(v)

    def get(self, k):
        return {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480}.get(k, 0)

    def _fill(self):
        now = time.monotonic()
        while self.t0 + self.next_k / self.FPS <= now:
            k = self.next_k
            self.produced[k] = self.t0 + k / self.FPS
            if len(self.queue) < self.bufsize:
                self.queue.append(k)
            self.next_k += 1

    def read(self):
        if self.released:
            return False, None
        self._fill()
        while not self.queue:
            time.sleep(max(0.0, self.t0 + self.next_k / self.FPS - time.monotonic()))
            self._fill()
        k = self.queue.pop(0)
        frame = np.zeros((4, 4, 3), np.uint8)
        frame[0, 0, 0] = k % 256
        return True, frame

    def release(self):
        self.released = True


_OPENED: list[OpenCVCamera] = []


def cam(rotation=0, device="/dev/video0"):
    c = OpenCVCamera("wrist", CameraCfg(backend="opencv", device=device, rotation=rotation))
    _OPENED.append(c)
    return c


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


def test_reopen_retries_while_the_device_is_still_busy(cap, monkeypatch):
    monkeypatch.setattr(OpenCVCamera, "REOPEN_WAIT_S", 0.0)
    cap.plan = [[None], False, False, [bgr_frame()]]  # busy twice, then free
    c = cam()
    c.open()
    assert tuple(c.grab()[0, 0]) == (0, 0, 255)
    assert len(cap.instances) == 4


def test_reopen_gives_up_after_its_tries(cap, monkeypatch):
    monkeypatch.setattr(OpenCVCamera, "REOPEN_WAIT_S", 0.0)
    cap.plan = [[None], False, False, False, False]
    c = cam()
    c.open()
    with pytest.raises(CameraError, match="4 reopen attempts failed"):
        c.grab()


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


def test_grab_after_idle_returns_a_frame_captured_after_the_request(monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", StreamCap)
    c = cam()
    c.open()
    try:
        time.sleep(0.3)  # idle: an unread driver queue would now hold frames from open time
        for _ in range(3):
            t_req = time.monotonic()
            frame = c.grab()
            k = int(frame[0, 0, 2])  # BGR channel 0 lands in RGB channel 2
            age = t_req - StreamCap.last.produced[k]
            assert age < 1 / StreamCap.FPS, f"frame {k} is {age * 1000:.0f} ms older than the request"
            time.sleep(0.1)
        assert StreamCap.last.props[cv2.CAP_PROP_BUFFERSIZE] == 1
    finally:
        c.close()
    assert StreamCap.last.released


def test_close_stops_the_reader_thread(cap):
    cap.plan = [[bgr_frame()]]
    c = cam()
    before = {t.name for t in threading.enumerate()}
    c.open()
    c.grab()
    c.close()
    leftover = [t for t in threading.enumerate() if t.name not in before and "wrist" in t.name]
    assert leftover == []
    assert cap.instances[0].released


def test_no_fresh_frame_names_the_camera(cap):
    cap.plan = [[None], [None]]
    c = cam()
    c.open()
    t0 = time.monotonic()
    with pytest.raises(CameraError, match="wrist"):
        c.grab()
    assert time.monotonic() - t0 < 2.0
    c.close()


class HungCap(FakeCap):
    """A capture whose read() hangs (a stalled USB camera) and records any release() that
    lands while a read() is still in progress."""

    READ_S = 0.4

    def __init__(self, device, api):
        super().__init__(device, api)
        self.reading = False
        self.released_mid_read = False
        self.read_returned = threading.Event()

    def read(self):
        self.reading = True
        try:
            if self.released:
                return False, None
            time.sleep(self.READ_S)
            return True, bgr_frame()
        finally:
            self.reading = False
            self.read_returned.set()

    def release(self):
        self.released_mid_read |= self.reading
        super().release()


def test_close_never_releases_while_a_read_is_in_progress(cap, monkeypatch):
    monkeypatch.setattr(cv2, "VideoCapture", HungCap)
    monkeypatch.setattr(OpenCVCamera, "JOIN_S", 0.05)  # join times out mid read
    c = cam()
    c.open()
    inst = cap.instances[0]
    time.sleep(0.05)  # the reader is now inside read()
    assert inst.reading
    c.close()
    assert not inst.released_mid_read
    deadline = time.monotonic() + 2
    while not inst.released and time.monotonic() < deadline:
        time.sleep(0.01)
    assert inst.released, "the reader thread releases the capture when its read returns"
    assert not inst.released_mid_read


def test_open_sets_a_read_timeout_where_supported(cap):
    cap.plan = [[bgr_frame()]]
    c = cam()
    c.open()
    c.grab()
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        assert cap.instances[0].props[cv2.CAP_PROP_READ_TIMEOUT_MSEC] == 1000


class SlowStartCap(FakeCap):
    """A webcam that delivers its first frame only START_S after open (after STREAMON)."""

    START_S = 0.6

    def __init__(self, device, api):
        super().__init__(device, api)
        self.t0 = time.monotonic()

    def read(self):
        if time.monotonic() - self.t0 < self.START_S:
            time.sleep(0.01)
            return False, None
        return super().read()


def test_grab_waits_4_s_for_the_first_frame_and_half_a_second_once_streaming():
    assert (OpenCVCamera.FIRST_FRAME_TIMEOUT_S, OpenCVCamera.FRESH_TIMEOUT_S) == (4.0, 0.5)


def test_first_grab_waits_for_a_slow_webcam(cap, monkeypatch):
    monkeypatch.setattr(OpenCVCamera, "FIRST_FRAME_TIMEOUT_S", 1.5)  # fixture: fresh is 0.2 s
    monkeypatch.setattr(cv2, "VideoCapture", SlowStartCap)
    cap.plan = [[bgr_frame()]]
    c = cam()
    c.open()
    assert c.grab().shape == (2, 3, 3)
    assert len(cap.instances) == 1  # no reopen while the first frame was on its way


def test_once_streaming_a_stall_reopens_after_the_short_wait(cap, monkeypatch):
    monkeypatch.setattr(OpenCVCamera, "FIRST_FRAME_TIMEOUT_S", 1.5)
    cap.plan = [[bgr_frame(), None], [bgr_frame()]]  # streams once, then the device fails
    c = cam()
    c.open()
    c.grab()
    time.sleep(0.05)
    t0 = time.monotonic()
    c.grab()  # the stalled first capture gives nothing fresh: reopen after ~0.2 s, not 1.5 s
    assert len(cap.instances) == 2
    assert time.monotonic() - t0 < 1.0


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
