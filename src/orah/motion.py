"""Motion controller: blocking moves along checked paths, stop/hold, relax and a motion watchdog.

Moves run in the caller's thread (the daemon uses worker threads); `stop`, `relax`,
`heartbeat` and `state` are safe to call from any other thread while a move runs.

- One move slot: a second move while one runs returns `rejected` with reason "busy".
- Every move is planned with `Envelope.plan` and fully checked with `Envelope.check_path`
  before anything is written; a rejected move writes nothing, not even torque.
- The control loop checks the stop event and the watchdog once per tick. On either it holds:
  it re-commands the last commanded waypoint with torque on and returns. Nothing writes to
  the arm after a move has returned.
- The watchdog only runs while moving; the heartbeat clock restarts when a move starts.
"""

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from orah.backends.base import ArmBackend
from orah.config import RobotCfg
from orah.kinematics import IKError, Kinematics, Pose, _rot, _rpy, urdf_joint_limits
from orah.safety import Envelope, SafetyViolation

MAX_DELTA_M = 0.05  # per component of a move_delta step
MIN_SPEED_SCALE = 0.05
STOP_WAIT_S = 2.0  # how long stop()/relax() wait for a running move to halt

Status = Literal["done", "stopped", "rejected", "watchdog"]


@dataclass
class MoveResult:
    status: Status
    reason: str = ""
    final_joints: dict[str, float] = field(default_factory=dict)


class _Reject(Exception):
    pass


def controller_limits(arm: ArmBackend) -> dict[str, tuple[float, float]]:
    """Intersection of the arm's (calibration) limits and the URDF hard limits, degrees."""
    out = dict(arm.joint_limits())
    for name, (ulo, uhi) in urdf_joint_limits().items():
        if name in out:
            lo, hi = out[name]
            out[name] = (max(lo, ulo), min(hi, uhi))
    return out


class MotionController:
    def __init__(
        self,
        arm: ArmBackend,
        envelope: Envelope,
        kin: Kinematics,
        cfg: RobotCfg,
        heartbeat_timeout_s: float,
        tick_s: float = 0.02,
    ):
        if not (math.isfinite(heartbeat_timeout_s) and heartbeat_timeout_s > 0):
            raise ValueError(f"heartbeat_timeout_s must be > 0, got {heartbeat_timeout_s}")
        if not (math.isfinite(tick_s) and tick_s > 0):
            raise ValueError(f"tick_s must be > 0, got {tick_s}")
        self.arm = arm
        self.envelope = envelope
        self.kin = kin
        self.cfg = cfg
        self.heartbeat_timeout_s = heartbeat_timeout_s
        self.tick_s = tick_s
        self.limits = controller_limits(arm)
        self._slot = threading.Lock()  # the single move slot
        self._io = threading.RLock()  # serializes every call into the arm backend
        self._state = threading.Lock()  # guards the flags below
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._moving = False
        self._torque = False  # torque as last commanded by this controller
        self._last_beat = time.monotonic()

    # ---- moves -------------------------------------------------------------------------

    def move_joints(self, target: dict[str, float], speed_scale: float = 1.0) -> MoveResult:
        return self._move(lambda current: dict(target), speed_scale)

    def move_ee(self, target: Pose, speed_scale: float = 1.0) -> MoveResult:
        return self._move(lambda current: self._ik(target, current), speed_scale)

    def move_delta(
        self,
        dxyz: tuple[float, float, float],
        drpy: tuple[float, float, float] | None = None,
        speed_scale: float = 1.0,
    ) -> MoveResult:
        """Relative move in the base frame; drpy None keeps it position only."""

        def goal(current: dict[str, float]) -> dict[str, float]:
            if len(dxyz) != 3 or not all(math.isfinite(d) for d in dxyz):
                raise _Reject(f"dxyz must be three finite numbers, got {dxyz}")
            if any(abs(d) > MAX_DELTA_M for d in dxyz):
                raise _Reject(f"each dxyz component must be within {MAX_DELTA_M} m, got {dxyz}")
            pose = self.kin.fk(current)
            xyz = tuple(float(p + d) for p, d in zip(pose.xyz, dxyz, strict=True))
            rpy = None
            if drpy is not None:
                if len(drpy) != 3 or not all(math.isfinite(d) for d in drpy):
                    raise _Reject(f"drpy must be three finite numbers, got {drpy}")
                rpy = _rpy(_rot(drpy) @ _rot(pose.rpy))  # rotation applied in the base frame
            return self._ik(Pose(xyz, rpy), current)

        return self._move(goal, speed_scale)

    def gripper(self, opening: float) -> MoveResult:
        def goal(current: dict[str, float]) -> dict[str, float]:
            if not (math.isfinite(opening) and 0.0 <= opening <= 100.0):
                raise _Reject(f"gripper opening must be within 0-100, got {opening}")
            return {"gripper": float(opening)}

        return self._move(goal, 1.0)

    def home(self) -> MoveResult:
        return self.move_joints(self.cfg.home)

    # ---- stop, relax, heartbeat, state --------------------------------------------------

    def stop(self) -> None:
        """Halt the running move (it returns `stopped` and holds); waits until it has halted.

        When idle this is a no-op: the arm already holds, or was relaxed on purpose.
        """
        with self._state:
            if self._moving:
                self._stop.set()
        self._idle.wait(STOP_WAIT_S)

    def relax(self) -> None:
        """Stop, then disable torque. Takes the move slot so no move can start in between."""
        self.stop()
        got = self._slot.acquire(timeout=STOP_WAIT_S)
        try:
            with self._io:
                self.arm.set_torque(False)
                self._torque = False
        finally:
            if got:
                self._slot.release()

    def heartbeat(self) -> None:
        with self._state:
            self._last_beat = time.monotonic()

    def state(self) -> dict:
        with self._io:
            joints = self.arm.read_joints()
        pose = self.kin.fk(joints)
        with self._state:
            moving, torque = self._moving, self._torque
        return {
            "joints": joints,
            "ee_pose": {"xyz": list(pose.xyz), "rpy": list(pose.rpy) if pose.rpy else None},
            "moving": moving,
            "torque": torque,
        }

    # ---- internals ----------------------------------------------------------------------

    def _ik(self, target: Pose, current: dict[str, float]) -> dict[str, float]:
        try:
            return self.kin.ik(target, seed=current, limits=self.limits)
        except IKError as exc:
            raise _Reject(f"IK failed: {exc}") from None

    def _read(self) -> dict[str, float]:
        with self._io:
            return self.arm.read_joints()

    def _check_goal(self, goal: dict[str, float], current: dict[str, float]) -> None:
        unknown = sorted(set(goal) - set(current))
        if unknown:
            raise _Reject(f"unknown joints: {unknown}")
        for name, value in goal.items():
            numeric = isinstance(value, int | float) and not isinstance(value, bool)
            if not (numeric and math.isfinite(value)):
                raise _Reject(f"joint {name} must be a finite number, got {value!r}")
            lo, hi = self.limits.get(name, (-math.inf, math.inf))
            if not lo <= value <= hi:
                raise _Reject(f"joint {name} = {value:.1f} outside limits [{lo:.1f}, {hi:.1f}]")

    def _move(
        self, make_goal: Callable[[dict[str, float]], dict[str, float]], speed_scale: float
    ) -> MoveResult:
        if not self._slot.acquire(blocking=False):
            return MoveResult("rejected", "busy", self._read())
        try:
            with self._state:
                self._stop.clear()  # a stop issued from here on applies to this move
                self._moving = True
                self._idle.clear()
                self._last_beat = time.monotonic()  # the watchdog counts from the move start
            current = self._read()
            try:
                if not math.isfinite(speed_scale):
                    raise _Reject(f"speed_scale must be finite, got {speed_scale}")
                scale = min(1.0, max(MIN_SPEED_SCALE, float(speed_scale)))
                goal = make_goal(current)
                self._check_goal(goal, current)
                waypoints = self.envelope.plan(
                    current, goal, self.cfg.max_joint_speed_dps * scale, tick_s=self.tick_s
                )
                self.envelope.check_path(waypoints)
            except (_Reject, SafetyViolation) as exc:
                return MoveResult("rejected", str(exc), current)
            status = self._run(waypoints)
            return MoveResult(status, _REASONS[status], self._read())
        finally:
            with self._state:
                self._moving = False
                self._stop.clear()
                self._idle.set()
            self._slot.release()

    def _run(self, waypoints: list[dict[str, float]]) -> Status:
        if self._stop.is_set():  # stopped while planning: nothing commanded yet
            return "stopped"
        with self._io:
            self.arm.set_torque(True)
            self._torque = True
        last = None
        t0 = time.monotonic()
        for i, wp in enumerate(waypoints, start=1):
            wait = t0 + i * self.tick_s - time.monotonic()
            if wait > 0:
                self._stop.wait(wait)  # wakes at once on stop
            status = self._interrupted()
            if status is not None:
                self._hold(last)
                return status
            with self._io:
                self.arm.write_joints(wp)
            last = wp
        return "done"

    def _interrupted(self) -> Status | None:
        if self._stop.is_set():
            return "stopped"
        with self._state:
            silent = time.monotonic() - self._last_beat
        if silent > self.heartbeat_timeout_s:
            return "watchdog"
        return None

    def _hold(self, last: dict[str, float] | None) -> None:
        """Re-command the last commanded waypoint with torque on (servos keep that goal)."""
        with self._io:
            if last is not None:
                self.arm.write_joints(last)
            self.arm.set_torque(True)
            self._torque = True


_REASONS: dict[str, str] = {
    "done": "",
    "stopped": "stop requested; holding at the last commanded waypoint",
    "watchdog": "no heartbeat while moving; holding at the last commanded waypoint",
}
