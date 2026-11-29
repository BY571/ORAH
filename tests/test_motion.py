import itertools
import math
import threading
import time

import numpy as np
import pytest

from orah.backends.fake import FakeArm
from orah.config import RobotCfg
from orah.kinematics import Kinematics, Pose
from orah.motion import MotionController, MoveResult, controller_limits
from orah.safety import Envelope

TICK = 0.005
JOIN_S = 5.0
HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -60.0,
    "elbow_flex": 60.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}
FAR = {"shoulder_pan": 90.0}  # 1.5 s at 60 deg/s: long enough to interrupt


class SignalArm(FakeArm):
    """FakeArm that sets an Event on its first write, so tests can wait for motion to start."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.first_write = threading.Event()
        self.torque_calls: list[bool] = []
        self.gripper_goals: list[float | None] = []

    def set_torque(self, enabled, gripper_goal=None):
        super().set_torque(enabled, gripper_goal)
        self.torque_calls.append(enabled)
        self.gripper_goals.append(gripper_goal)

    def write_joints(self, target):
        super().write_joints(target)
        self.first_write.set()


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


def _cfg(**over) -> RobotCfg:
    raw = {
        "backend": "fake",
        "port": "x",
        "robot_id": "t",
        "workspace": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)},
        "max_joint_speed_dps": 60.0,
        "home": {**HOME, "shoulder_lift": -50.0, "elbow_flex": 50.0},
    }
    raw.update(over)
    return RobotCfg.model_validate(raw)


def _make(kin, timeout=5.0, initial=HOME, arm_kw=None, **cfg_over):
    arm = SignalArm(initial=initial, **(arm_kw or {}))
    arm.connect()
    cfg = _cfg(**cfg_over)
    limits = controller_limits(arm)
    ctl = MotionController(arm, Envelope(cfg, kin, limits), kin, cfg, timeout, tick_s=TICK)
    return arm, ctl


def _in_thread(fn, *args, **kw):
    box = {}

    def run():
        box["result"] = fn(*args, **kw)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _join(t):
    t.join(JOIN_S)
    assert not t.is_alive(), "move thread did not finish"


def _assert_frozen(arm):
    """After the move returned, nothing may write to the arm any more."""
    n = len(arm.history)
    time.sleep(40 * TICK)
    assert len(arm.history) == n


def test_move_joints_reaches_target(kin):
    arm, ctl = _make(kin)
    goal = {**HOME, "shoulder_pan": 10.0, "wrist_flex": -5.0}
    res = ctl.move_joints(goal)
    assert isinstance(res, MoveResult)
    assert res.status == "done", res.reason
    assert res.final_joints == pytest.approx(goal)
    assert arm.history[-1] == pytest.approx(goal)
    assert arm.torque is True
    steps = [HOME, *arm.history]
    for a, b in itertools.pairwise(steps):
        assert max(abs(b[n] - a[n]) for n in a) <= 60.0 * TICK + 1e-6


def test_partial_target_keeps_other_joints(kin):
    _arm, ctl = _make(kin)
    res = ctl.move_joints({"shoulder_pan": -5.0})
    assert res.status == "done"
    assert res.final_joints == pytest.approx({**HOME, "shoulder_pan": -5.0})


def test_speed_scale_slows_and_is_clamped(kin):
    counts = {}
    for scale in (1.0, 0.5, 0.05, 7.0):
        arm, ctl = _make(kin)
        assert ctl.move_joints({"shoulder_pan": 3.0}, speed_scale=scale).status == "done"
        counts[scale] = len(arm.history)
    # the tip cap also scales, so counts are proportional up to rounding
    assert counts[0.5] == pytest.approx(2 * counts[1.0], abs=2)
    assert counts[0.05] == pytest.approx(20 * counts[1.0], abs=20)  # the minimum is honoured
    assert counts[7.0] == counts[1.0]  # clamped to 1


@pytest.mark.parametrize("scale", [0.0, -1.0, 0.01, math.nan, math.inf])
def test_bad_speed_scale_rejected(kin, scale):
    arm, ctl = _make(kin)
    res = ctl.move_joints({"shoulder_pan": 3.0}, speed_scale=scale)
    assert res.status == "rejected"
    assert "speed_scale" in res.reason
    assert arm.history == []


def test_stop_from_other_thread_halts_and_holds(kin):
    arm, ctl = _make(kin)
    t, box = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    time.sleep(0.05)
    ctl.stop()
    assert ctl.state()["moving"] is False  # stop() returns once the move has halted
    _join(t)
    res = box["result"]
    assert res.status == "stopped"
    assert arm.torque is True
    assert 0.0 < res.final_joints["shoulder_pan"] < 90.0
    assert arm.history[-1] == arm.history[-2]  # hold re-commands the last waypoint
    assert res.final_joints == arm.history[-1]
    _assert_frozen(arm)


def test_stop_latches_until_resume(kin):
    arm, ctl = _make(kin)
    t, _ = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    ctl.stop()
    _join(t)
    n = len(arm.history)
    res = ctl.move_joints({"shoulder_pan": 1.0})
    assert res.status == "stopped"
    assert "resume" in res.reason
    assert len(arm.history) == n
    ctl.resume()
    assert ctl.move_joints({"shoulder_pan": 1.0}).status == "done"


@pytest.mark.parametrize(
    "call",
    [lambda c: c.move_joints({"shoulder_pan": 1.0}), lambda c: c.home(),
     lambda c: c.gripper(50.0), lambda c: c.move_delta((0.0, 0.0, 0.01)),
     lambda c: c.move_ee(Pose((0.25, 0.0, 0.15)))],
    ids=["joints", "home", "gripper", "delta", "ee"],
)
def test_stop_between_moves_blocks_next_move(kin, call):
    arm, ctl = _make(kin)
    ctl.stop()  # idle stop still latches
    assert arm.history == []
    res = call(ctl)
    assert res.status == "stopped"
    assert "the operator must resume the arm" in res.reason
    assert res.final_joints == HOME
    assert arm.history == []
    ctl.resume()
    assert call(ctl).status == "done"


class _HookLock:
    """Lock wrapper that runs a hook right after a successful acquire (the acquire window)."""

    def __init__(self, hook):
        self._lock = threading.Lock()
        self.hook = hook

    def acquire(self, *a, **kw):
        ok = self._lock.acquire(*a, **kw)
        if ok and self.hook is not None:
            hook, self.hook = self.hook, None
            hook()
        return ok

    def release(self):
        self._lock.release()


def test_stop_in_acquire_window_not_lost(kin):
    arm, ctl = _make(kin)
    ctl._slot = _HookLock(ctl.stop)  # stop lands after the slot is taken, before the move starts
    res = ctl.move_joints(FAR)
    assert res.status == "stopped"
    assert arm.history == []


def test_relax_race_move_between_stop_and_slot(kin):
    arm, ctl = _make(kin)
    racer = {}
    real_halt = ctl._halt_running  # relax's halt step (it latched just before)

    def stop_then_race():
        real_halt()
        t, box = _in_thread(ctl.move_joints, FAR)  # a move arriving inside relax()
        t.join(JOIN_S)
        racer["result"] = box.get("result")

    ctl._halt_running = stop_then_race
    ctl.relax()
    assert racer["result"].status == "stopped"
    assert arm.history == []
    assert arm.torque is False
    assert arm.torque_calls[-1] is False
    _assert_frozen(arm)
    assert arm.torque is False


def test_relax_while_moving_never_reenables_torque(kin):
    arm, ctl = _make(kin)
    t, box = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    ctl.relax()
    assert arm.torque_calls[-1] is False  # nothing enabled torque after relax turned it off
    _join(t)
    assert box["result"].status == "stopped"
    _assert_frozen(arm)
    assert arm.torque is False
    assert arm.torque_calls[-1] is False


def test_stop_when_idle_writes_nothing(kin):
    arm, ctl = _make(kin)
    ctl.stop()
    assert arm.history == []


def test_torque_on_at_start(kin):
    arm, ctl = _make(kin)
    assert arm.torque is True
    assert arm.torque_calls == [True]
    assert ctl.state()["torque"] is True


def test_grip_on_object_is_kept_through_later_moves(kin):
    # the gripper closes on an object: commanded 0, but it reads 30 (blocked)
    arm, ctl = _make(kin, initial={**HOME, "gripper": 60.0}, arm_kw={"gripper_block": 30.0})
    assert ctl.gripper(0.0).status == "done"
    assert arm.read_joints()["gripper"] == 30.0
    arm.history.clear()
    assert ctl.move_delta((0.01, 0.0, 0.0)).status == "done"
    assert ctl.move_joints({"shoulder_pan": 5.0}).status == "done"
    assert arm.history and {wp["gripper"] for wp in arm.history} == {0.0}
    assert arm.goal["gripper"] == 0.0  # the squeeze never loosens
    assert arm.torque_calls == [True]  # torque was on: no move re-enabled (re-aligned) it


def test_controller_init_commands_the_read_gripper(kin):
    arm, _ctl = _make(kin, initial={**HOME, "gripper": 42.0})
    assert arm.gripper_goals == [42.0]


def test_move_after_relax_reenables_once_holding_present_gripper(kin):
    arm, ctl = _make(kin, initial={**HOME, "gripper": 60.0}, arm_kw={"gripper_block": 30.0})
    assert ctl.gripper(0.0).status == "done"
    ctl.relax()
    ctl.resume()
    arm.gripper_block = 45.0  # the hand opened a bit while limp
    arm.goal["gripper"] = 45.0
    assert ctl.move_joints({"shoulder_pan": 2.0}).status == "done"
    assert arm.torque_calls == [True, False, True]
    assert arm.gripper_goals[-1] == 45.0  # re-synced from the read, no snap to 0
    assert {wp["gripper"] for wp in arm.history[-3:]} == {45.0}


class FlakyArm(SignalArm):
    """The serial bus fails on the n-th write of a move (a cable glitch mid move)."""

    def __init__(self, fail_at, **kw):
        super().__init__(**kw)
        self.fail_at, self.writes = fail_at, 0

    def write_joints(self, target):
        self.writes += 1
        if self.writes == self.fail_at:
            raise OSError("serial write failed")
        super().write_joints(target)


def test_backend_error_mid_move_holds_and_returns_error(kin):
    arm = FlakyArm(5, initial=HOME)
    arm.connect()
    cfg = _cfg()
    ctl = MotionController(arm, Envelope(cfg, kin, controller_limits(arm)), kin, cfg, 5.0,
                           tick_s=TICK)
    res = ctl.move_joints(FAR)
    assert res.status == "error"
    assert "serial write failed" in res.reason
    assert len(arm.history) == 5 and arm.history[-1] == arm.history[-2]  # 4 waypoints + hold
    assert ctl.moving is False
    assert ctl.move_joints({"shoulder_pan": 1.0}).status == "done"  # the slot was released


class DeadBusArm(SignalArm):
    """From the n-th write on, writes fail (the hold too); reads fail when `reads_fail`."""

    def __init__(self, fail_from, reads_fail=False, **kw):
        super().__init__(**kw)
        self.fail_from, self.writes, self.reads_fail, self.failing = fail_from, 0, reads_fail, False

    def write_joints(self, target):
        self.writes += 1
        if self.writes >= self.fail_from:
            self.failing = True
            raise OSError("serial write failed")
        super().write_joints(target)

    def read_joints(self):
        if self.failing and self.reads_fail:
            raise OSError("serial read failed")
        return super().read_joints()


def _ctl(arm, kin):
    arm.connect()
    cfg = _cfg()
    return MotionController(arm, Envelope(cfg, kin, controller_limits(arm)), kin, cfg, 5.0,
                            tick_s=TICK)


def test_a_single_transient_backend_error_does_not_latch(kin):
    ctl = _ctl(FlakyArm(5, initial=HOME), kin)  # one failed write; hold and read work
    assert ctl.move_joints(FAR).status == "error"
    assert ctl.state()["stop_latched"] is False
    assert ctl.latched_by is None


@pytest.mark.parametrize("reads_fail", [False, True], ids=["hold-fails", "hold-and-read-fail"])
def test_backend_error_latches_when_the_hold_also_fails(kin, reads_fail):
    ctl = _ctl(DeadBusArm(5, reads_fail=reads_fail, initial=HOME), kin)
    res = ctl.move_joints(FAR)
    assert res.status == "error"
    assert ctl.latched_by == "backend"
    assert ctl.stop_latched is True  # state() would read the dead bus
    assert "serial write failed" in res.reason and "the operator must resume" in res.reason
    assert ctl.move_joints({"shoulder_pan": 1.0}).status == "stopped"


def test_backend_error_latches_when_the_follow_up_read_fails(kin):
    class HoldOkReadFails(FlakyArm):
        def read_joints(self):
            if self.writes >= self.fail_at:
                raise OSError("serial read failed")
            return super().read_joints()

    ctl = _ctl(HoldOkReadFails(5, initial=HOME), kin)
    res = ctl.move_joints(FAR)
    assert res.status == "error"
    assert ctl.latched_by == "backend"
    assert ctl.stop_latched is True and "serial write failed" in res.reason


class ReadFailArm(SignalArm):
    """read_joints raises once armed (the bus drops between two moves)."""

    fail_reads = 0

    def read_joints(self):
        if self.fail_reads:
            self.fail_reads -= 1
            raise OSError("serial read failed")
        return super().read_joints()


def test_backend_read_failure_before_planning_is_an_error_result(kin):
    arm = ReadFailArm(initial=HOME)
    arm.connect()
    cfg = _cfg()
    ctl = MotionController(arm, Envelope(cfg, kin, controller_limits(arm)), kin, cfg, 5.0,
                           tick_s=TICK)
    writes = len(arm.history)
    arm.fail_reads = 1
    res = ctl.move_joints({"shoulder_pan": 10.0})
    assert res.status == "error"
    assert "serial read failed" in res.reason and "nothing was written" in res.reason
    assert len(arm.history) == writes
    assert ctl.moving is False
    assert ctl.move_joints({"shoulder_pan": 1.0}).status == "done"  # the slot was released


def test_relax_disables_torque(kin):
    arm, ctl = _make(kin)
    assert ctl.move_joints({"shoulder_pan": 1.0}).status == "done"
    assert ctl.state()["torque"] is True
    ctl.relax()
    assert arm.torque is False
    assert ctl.state()["torque"] is False


def test_relax_during_move_stops_then_torque_off(kin):
    arm, ctl = _make(kin)
    t, box = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    ctl.relax()
    _join(t)
    assert box["result"].status == "stopped"
    assert arm.torque is False
    _assert_frozen(arm)
    assert arm.torque is False


def test_watchdog_trips_without_heartbeat(kin):
    arm, ctl = _make(kin, timeout=0.1)
    t0 = time.monotonic()
    res = ctl.move_joints(FAR)
    assert res.status == "watchdog"
    assert time.monotonic() - t0 < 1.0
    assert 0.0 < res.final_joints["shoulder_pan"] < 90.0
    assert arm.torque is True
    assert arm.history[-1] == arm.history[-2]
    _assert_frozen(arm)


def test_heartbeat_keeps_move_alive(kin):
    _arm, ctl = _make(kin, timeout=0.1)
    done = threading.Event()

    def beat():
        while not done.wait(0.02):
            ctl.heartbeat()

    hb = threading.Thread(target=beat, daemon=True)
    hb.start()
    try:
        res = ctl.move_joints({"shoulder_pan": 30.0})  # 0.5 s, five times the timeout
    finally:
        done.set()
        hb.join(JOIN_S)
    assert res.status == "done", res.reason
    assert res.final_joints["shoulder_pan"] == pytest.approx(30.0)


def test_no_watchdog_when_idle(kin):
    arm, ctl = _make(kin, timeout=0.1)
    time.sleep(0.3)
    assert arm.history == []  # nothing happened while idle
    res = ctl.move_joints({"shoulder_pan": 1.0})
    assert res.status == "done", res.reason


def test_concurrent_move_busy(kin):
    arm, ctl = _make(kin)
    t, box = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    res = ctl.move_joints({"shoulder_pan": -10.0})
    assert res.status == "rejected"
    assert res.reason == "busy"
    ctl.stop()
    _join(t)
    assert box["result"].status == "stopped"
    assert all(h["shoulder_pan"] >= 0.0 for h in arm.history)  # the busy move never wrote


@pytest.mark.parametrize("d", [(0.06, 0.0, 0.0), (0.0, -0.051, 0.0), (0.0, 0.0, 0.2)])
def test_move_delta_too_large_rejected(kin, d):
    arm, ctl = _make(kin)
    res = ctl.move_delta(d)
    assert res.status == "rejected"
    assert "0.05" in res.reason
    assert arm.history == []


@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.move_joints({"elbow_flex": 98.0}),  # inside FakeArm limits, outside URDF
        lambda c: c.move_joints({"elbow": 10.0}),
        lambda c: c.move_joints({"shoulder_pan": math.nan}),
        lambda c: c.move_joints({"shoulder_lift": 60.0, "elbow_flex": 60.0, "wrist_flex": 40.0}),
        lambda c: c.move_ee(Pose((1.0, 0.0, 0.1))),
        lambda c: c.move_delta((0.0, 0.0, 0.0), speed_scale=math.nan),
        lambda c: c.move_joints({"shoulder_pan": 1.0}, speed_scale=0.0),
        lambda c: c.gripper(120.0),
        lambda c: c.gripper(-1.0),
    ],
    ids=["urdf_limit", "unknown_joint", "nan", "into_table", "ik_fail", "nan_speed",
         "gripper_high", "gripper_low", "zero_speed"],
)
def test_rejected_move_does_not_write(kin, call):
    arm, ctl = _make(kin)
    res = call(ctl)
    assert res.status == "rejected"
    assert res.reason
    assert arm.history == []
    assert arm.torque_calls == [True]  # only the controller start touched torque
    assert res.final_joints == HOME


def test_move_ee_reaches_position_and_keeps_roll(kin):
    _arm, ctl = _make(kin, initial={**HOME, "wrist_roll": 15.0})
    target = kin.fk({**HOME, "shoulder_pan": 15.0, "shoulder_lift": -40.0}).xyz
    res = ctl.move_ee(Pose(target))
    assert res.status == "done", res.reason
    assert np.linalg.norm(np.array(kin.fk(res.final_joints).xyz) - target) <= 0.005
    assert res.final_joints["wrist_roll"] == 15.0


def test_move_ee_uses_controller_limits(kin):
    # same scenario as the kinematics limits test: the seed solution needs wrist_flex > 80
    # (table lowered: this joint path sweeps low, and only the IK choice is under test here)
    start = {**HOME, "shoulder_lift": -90.0, "elbow_flex": 90.0}
    _arm, ctl = _make(kin, initial=start, table_z=-0.5)
    ctl.limits["wrist_flex"] = (-80.0, 80.0)
    target = kin.fk({**HOME, "shoulder_lift": 0.0, "elbow_flex": 60.0, "wrist_flex": 60.0}).xyz
    res = ctl.move_ee(Pose(target))
    assert res.status == "done", res.reason
    assert -80.0 <= res.final_joints["wrist_flex"] <= 80.0


def test_move_delta_moves_in_base_frame(kin):
    _arm, ctl = _make(kin)
    before = np.array(kin.fk(HOME).xyz)
    res = ctl.move_delta((0.0, 0.03, -0.02))
    assert res.status == "done", res.reason
    after = np.array(kin.fk(res.final_joints).xyz)
    assert np.linalg.norm(after - before - (0.0, 0.03, -0.02)) <= 0.005


def test_gripper_moves_only_gripper(kin):
    _arm, ctl = _make(kin)
    res = ctl.gripper(50.0)
    assert res.status == "done"
    assert res.final_joints == pytest.approx({**HOME, "gripper": 50.0})


def test_home_reaches_config_home(kin):
    _arm, ctl = _make(kin)
    res = ctl.home()
    assert res.status == "done"
    assert res.final_joints == pytest.approx(ctl.cfg.home)


def test_state_reports(kin):
    _arm, ctl = _make(kin)
    s = ctl.state()
    assert s["joints"] == HOME
    assert s["ee_pose"]["xyz"] == pytest.approx(kin.fk(HOME).xyz)
    assert len(s["ee_pose"]["rpy"]) == 3
    assert s["moving"] is False
    assert s["torque"] is True
    assert s["stop_latched"] is False and s["stop_reason"] is None


def test_state_reports_stop_latch_and_reason(kin):
    _arm, ctl = _make(kin)
    ctl.stop()
    s = ctl.state()
    assert ctl.stop_latched is True
    assert s["stop_latched"] is True and "operator must resume" in s["stop_reason"]
    ctl.resume()
    assert ctl.stop_latched is False and ctl.state()["stop_reason"] is None
    _arm, ctl = _make(kin, timeout=0.1)
    assert ctl.move_joints(FAR).status == "watchdog"
    assert "watchdog" in ctl.state()["stop_reason"]


def test_state_while_moving(kin):
    arm, ctl = _make(kin)
    t, _ = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    assert ctl.state()["moving"] is True
    assert ctl.moving is True
    ctl.stop()
    _join(t)


def test_controller_limits_intersect_arm_and_urdf():
    arm = FakeArm(limits={**FakeArm().joint_limits(), "shoulder_pan": (-30.0, 200.0)})
    lim = controller_limits(arm)
    assert lim["shoulder_pan"] == pytest.approx((-30.0, 110.0), abs=0.01)  # arm lo, URDF hi
    assert lim["elbow_flex"] == pytest.approx((-96.83, 96.83), abs=0.01)
    assert lim["gripper"] == (0.0, 100.0)


def test_bad_heartbeat_timeout_rejected(kin):
    arm = FakeArm()
    cfg = _cfg()
    with pytest.raises(ValueError):
        MotionController(arm, Envelope(cfg, kin, controller_limits(arm)), kin, cfg, 0.0)


# ---- out-of-envelope recovery (R18) ----------------------------------------------------------

REST = {**HOME, "shoulder_lift": -100.0, "elbow_flex": 100.0, "wrist_flex": 60.0}  # old rest


def test_home_from_old_rest_pose(kin):
    # tip cap loosened so the test stays about the joint cap and finishes inside the watchdog
    arm, ctl = _make(kin, initial=REST, max_ee_speed_mps=1.0)
    assert ctl.envelope.violation(REST)[0] > 0  # elbow 100 is past the URDF limit 96.8
    res = ctl.home()
    assert res.status == "done", res.reason
    assert res.final_joints == pytest.approx(ctl.cfg.home)
    # recovery moves are capped at a quarter of the speed
    steps = [REST, *arm.history]
    worst = max(max(abs(b[n] - a[n]) for n in a) for a, b in itertools.pairwise(steps))
    assert worst <= 0.25 * 60.0 * TICK + 1e-6


def test_recovery_move_getting_worse_rejected(kin):
    start = {**HOME, "shoulder_lift": -100.0, "elbow_flex": 99.0}
    arm, ctl = _make(kin, initial=start)
    res = ctl.move_joints({"shoulder_lift": 90.0, "elbow_flex": 90.0})  # sweeps below the table
    assert res.status == "rejected"
    assert res.reason.startswith("arm is outside the safe envelope (elbow_flex 99.0 > 96.8)")
    assert "home()" in res.reason
    assert "ask the operator to relax the arm, move it by hand into the workspace" in res.reason
    assert arm.history == []


def test_gripper_allowed_from_outside(kin):
    arm, ctl = _make(kin, initial=REST)
    res = ctl.gripper(40.0)
    assert res.status == "done", res.reason
    assert res.final_joints == pytest.approx({**REST, "gripper": 40.0})
    assert all(h["elbow_flex"] == REST["elbow_flex"] for h in arm.history)  # arm stayed put


class GatedArm(SignalArm):
    """Arm whose writes block while `gate` is closed (a slow or hung serial call)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.gate = threading.Event()
        self.gate.set()
        self.in_write = threading.Event()

    def write_joints(self, target):
        self.in_write.set()
        self.gate.wait(JOIN_S)
        super().write_joints(target)


def test_relax_waits_for_a_slow_move_then_torque_off(kin, monkeypatch):
    import orah.motion

    monkeypatch.setattr(orah.motion, "STOP_WAIT_S", 0.05)  # stop() gives up quickly
    arm = GatedArm(initial=HOME)
    arm.connect()
    cfg = _cfg()
    ctl = MotionController(arm, Envelope(cfg, kin, controller_limits(arm)), kin, cfg, 5.0, TICK)
    t, box = _in_thread(ctl.move_joints, FAR)
    assert arm.first_write.wait(JOIN_S)
    arm.gate.clear()
    arm.in_write.clear()
    assert arm.in_write.wait(JOIN_S)  # the move is now stuck inside a write
    after = {}

    def relax():
        ctl.relax()  # an exception here leaves `after` empty and fails below
        after["n"] = len(arm.history)

    r = threading.Thread(target=relax, daemon=True)
    r.start()
    r.join(0.3)
    assert r.is_alive()  # relax must not turn torque off under a running move
    assert arm.torque is True
    arm.gate.set()
    r.join(JOIN_S)
    assert not r.is_alive()
    _join(t)
    assert box["result"].status == "stopped"
    assert arm.torque_calls[-1] is False
    assert len(arm.history) == after["n"]  # nothing written after relax returned
    _assert_frozen(arm)


def test_watchdog_trip_latches_until_resume(kin):
    arm, ctl = _make(kin, timeout=0.1)
    assert ctl.move_joints(FAR).status == "watchdog"
    n = len(arm.history)
    res = ctl.move_joints({"shoulder_pan": 1.0})
    assert res.status == "stopped"
    assert "watchdog" in res.reason and "operator must resume" in res.reason
    assert len(arm.history) == n
    ctl.resume()
    ctl.heartbeat()
    assert ctl.move_joints({"shoulder_pan": 1.0}).status == "done"


# ---- latch epoch (R28) ------------------------------------------------------------------------


def test_stop_returns_epoch_and_whether_already_latched(kin):
    _, ctl = _make(kin)
    first, already, _ = ctl.stop("session")
    assert already is False
    second, already, prev = ctl.stop("cli")
    assert already is True and second == first + 1 and prev == "session"
    assert ctl.state()["latched_by"] == "cli"


def test_resume_with_stale_stop_id_is_refused(kin):
    _, ctl = _make(kin)
    own, *_ = ctl.stop("session")
    ctl.stop("cli")  # operator stops on top of the session's own stop
    assert ctl.resume(own) is False
    assert ctl.stop_latched and ctl.state()["latched_by"] == "cli"
    assert ctl.resume() is True  # unconditional operator resume
    assert not ctl.stop_latched and ctl.state()["latched_by"] is None


def test_resume_with_current_stop_id_clears(kin):
    _, ctl = _make(kin)
    own, *_ = ctl.stop("session")
    assert ctl.resume(own) is True
    assert not ctl.stop_latched


def test_relax_and_watchdog_bump_the_epoch(kin):
    _, ctl = _make(kin, timeout=0.1)
    own, *_ = ctl.stop("session")
    ctl.resume(own)
    own, *_ = ctl.stop("session")
    ctl.relax("cli")
    assert ctl.resume(own) is False and ctl.state()["latched_by"] == "cli"
    ctl.resume()
    ctl.heartbeat()
    own, *_ = ctl.stop("session")
    ctl.resume(own)
    own2, *_ = ctl.stop("session")
    ctl.resume(own2)
    assert ctl.move_joints(FAR).status == "watchdog"
    assert ctl.resume(own2) is False and ctl.state()["latched_by"] == "watchdog"


def test_stop_on_top_of_a_latch_is_not_resumable(kin):
    _, ctl = _make(kin)
    ctl.stop("cli")
    piggy, already, _ = ctl.stop("code")
    assert already is True
    assert ctl.resume(piggy) is False  # a later stop cannot launder the operator's latch
    assert ctl.stop_latched and ctl.state()["latched_by"] == "code"
    assert ctl.resume() is True


def test_speed_scale_scales_tip_cap_too(kin):
    counts = {}
    for scale in (1.0, 0.5):
        arm, ctl = _make(kin, max_ee_speed_mps=0.02)  # tip cap binds
        assert ctl.move_joints({"shoulder_pan": 3.0}, speed_scale=scale).status == "done"
        counts[scale] = len(arm.history)
    assert counts[0.5] == pytest.approx(2 * counts[1.0], abs=2)


def test_speed_scale_scales_joint_cap_exactly(kin):
    counts = {}
    for scale in (1.0, 0.5, 0.05, 7.0):
        arm, ctl = _make(kin, max_ee_speed_mps=1e6)  # tip cap out of the way
        assert ctl.move_joints({"shoulder_pan": 3.0}, speed_scale=scale).status == "done"
        counts[scale] = len(arm.history)
    assert counts[0.5] == 2 * counts[1.0]
    assert counts[0.05] == 20 * counts[1.0]
    assert counts[7.0] == counts[1.0]


class LaggingArm(FakeArm):
    """The servos trail the goal: every read closes half of the remaining gap."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pos = None

    def _present(self):
        goal = super()._present()
        if self.pos is None:
            self.pos = dict(goal)
        self.pos = {j: p + (goal[j] - p) / 2 for j, p in self.pos.items()}
        return dict(self.pos)


def test_move_reports_the_joints_after_the_servos_came_to_rest(kin):
    arm = LaggingArm(initial=HOME)
    arm.connect()
    cfg = _cfg()
    ctl = MotionController(arm, Envelope(cfg, kin, controller_limits(arm)), kin, cfg, 5.0,
                           tick_s=TICK)
    target = {**HOME, "shoulder_pan": HOME["shoulder_pan"] + 20.0}
    res = ctl.move_joints(target)
    assert res.status == "done"
    # read at once after the last write it would trail by about half the final step
    assert abs(res.final_joints["shoulder_pan"] - target["shoulder_pan"]) < 0.5


# ---- closing the gap the servos leave under load ----------------------------------------

class SaggingArm(FakeArm):
    """The servos stop short of their goal by a fixed amount per joint (gravity), optionally
    never past a hard stop; every goal written is kept."""

    def __init__(self, sag, stop_at=None, **kw):
        super().__init__(**kw)
        self.sag, self.stop_at, self.writes = sag, stop_at or {}, []

    def write_joints(self, joints):
        super().write_joints(joints)
        self.writes.append(dict(joints))

    def _present(self):
        out = super()._present()
        for j, s in self.sag.items():
            out[j] -= s
        for j, hi in self.stop_at.items():
            out[j] = min(out[j], hi)
        return out


def _sag_ctl(arm, kin, **cfg_over):
    arm.connect()
    cfg = _cfg(**cfg_over)
    env = Envelope(cfg, kin, controller_limits(arm))
    return MotionController(arm, env, kin, cfg, 5.0, tick_s=TICK), env


def test_a_sagging_joint_is_brought_to_its_target(kin):
    arm = SaggingArm({"shoulder_lift": 2.0, "elbow_flex": 1.5}, initial=HOME)
    ctl, _ = _sag_ctl(arm, kin)
    target = {**HOME, "shoulder_pan": 10.0}
    res = ctl.move_joints(target)
    assert res.status == "done"
    for j in ("shoulder_pan", "shoulder_lift", "elbow_flex"):
        assert abs(res.final_joints[j] - target[j]) <= 0.5, (j, res.final_joints[j])


def test_the_extra_push_is_capped_and_never_touches_the_gripper(kin):
    # shoulder_lift is held back by a hard stop 10 degrees short: the command goes at most
    # CORRECT_MAX_DEG past the target, the gripper (sagging too) is never commanded past its goal
    target = {**HOME, "shoulder_lift": -40.0, "gripper": 30.0}
    arm = SaggingArm({"gripper": 5.0}, stop_at={"shoulder_lift": -50.0}, initial=HOME)
    ctl, _ = _sag_ctl(arm, kin)
    assert ctl.move_joints(target).status == "done"
    lift = [w["shoulder_lift"] for w in arm.writes]
    assert max(lift) == pytest.approx(target["shoulder_lift"] + 4.0)
    assert all(w.get("gripper", 30.0) <= 30.0 for w in arm.writes)


def test_a_correction_never_commands_a_pose_outside_the_envelope(kin):
    """A target just inside the table limit, with joints that stop short in the direction
    that raises the tip: the push down toward the table is shrunk or dropped, so no written
    command is below the limit."""
    sag = {"shoulder_lift": 3.0, "elbow_flex": 3.0}
    arm = SaggingArm(sag, initial=HOME)
    ctl, env = _sag_ctl(arm, kin)
    start = kin.fk(HOME).xyz
    lo = None
    for z in np.arange(start[2], -0.2, -0.002):  # lowest reachable target inside the envelope
        try:
            j = kin.ik(Pose((start[0], start[1], float(z))), seed=HOME, limits=controller_limits(arm))
        except Exception:  # noqa: BLE001
            break
        if env.violation(j)[0] > 0:
            break
        lo = j
    assert lo is not None
    assert env.violation({j: lo[j] + sag.get(j, 0.0) for j in lo})[0] > 0  # a full push would
    ctl.move_joints(lo)
    assert all(env.violation({**HOME, **w})[0] <= 0 for w in arm.writes)


def test_a_stop_during_the_correction_is_reported(kin):
    arm = SaggingArm({"shoulder_lift": 3.0}, initial=HOME)
    ctl, _ = _sag_ctl(arm, kin)
    orig = ctl._settle
    calls = []

    def settle_then_stop(last):
        calls.append(1)
        if len(calls) == 2:  # the settle after the first correction ramp
            ctl.stop()
        return orig(last)

    ctl._settle = settle_then_stop
    assert ctl.move_joints({**HOME, "shoulder_pan": 5.0}).status == "stopped"
