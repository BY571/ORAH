"""Motion controller: blocking moves along checked paths, stop/hold, relax and a motion watchdog.

Moves run in the caller's thread (the daemon uses worker threads); `stop`, `relax`,
`heartbeat` and `state` are safe to call from any other thread while a move runs.

- One move slot: a second move while one runs returns `rejected` with reason "busy".
- Every move is planned with `Envelope.plan` and fully checked with `Envelope.check_path`
  before anything is written; a rejected move writes nothing, not even torque.
- The control loop checks the stop event and the watchdog once per tick. On either it holds
  at the last commanded waypoint: torque on and that waypoint written again as the goal
  (the arm stops within one tick of it), then it returns. Nothing writes to the arm after a
  move has returned.
- `stop()` latches: until `resume()`, every move returns `stopped` without planning or
  writing. A stop can therefore not be lost in the window where a move is starting.
- Latch epoch: every stop, relax and watchdog trip increments it and records who latched.
  `resume(stop_id)` clears only while the epoch is still `stop_id`, so a client resuming its
  own automatic stop never clears a later operator stop; `resume()` clears unconditionally.
- The watchdog only runs while moving; the heartbeat clock restarts when a move starts. A
  watchdog trip holds and latches the stop like `stop()` does.
- From a start outside the envelope only recovery paths are allowed (see
  `Envelope.check_path`), at no more than RECOVERY_SPEED_SCALE.
- A backend exception mid move (a failing bus) is caught: the controller writes a hold at
  the last commanded waypoint (best effort) and the move returns status "error". If the hold
  or the follow-up read fails too, the stop latches (latched_by "backend"). A read
  failure before planning returns "error" too, with nothing written.
- Torque is enabled when the controller is created; only `relax()` disables it. A move
  enables it again only when it is off (after relax), never while it is on: re-enabling
  re-aligns the arm goals with the present (gravity-sagged) pose.
- The controller keeps the last commanded gripper opening (first read at creation) and every
  move plans from it, so a gripper blocked on an object keeps being commanded closed.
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
from orah.safety import RECOVERY_SPEED_SCALE, Envelope, SafetyViolation

MAX_DELTA_M = 0.05  # per component of a move_delta step
MIN_SPEED_SCALE = 0.05
SETTLE_MAX_S = 1.0  # longest wait for the servos to come to rest after a move
SETTLE_POLL_S = 0.05
SETTLE_STILL_DEG = 0.2  # largest arm joint change between two polls that counts as at rest
# Under load (gravity) the servos stop short of their goal by a degree or a few, which at the
# tip is a centimetre. After a move settles, each arm joint still off by more than
# CORRECT_MIN_DEG is commanded past its target by that error, at most CORRECT_MAX_DEG in total
# and CORRECT_PASSES times, and only with commands that stay inside the safety envelope.
CORRECT_MIN_DEG = 0.5
CORRECT_MAX_DEG = 4.0
CORRECT_PASSES = 2
STOP_WAIT_S = 2.0  # how long stop() waits for a running move to halt
# Clients that run agent code: they may resume only their own stop (by stop_id), never a
# latch someone else set (R31).
AGENT_CLIENTS = frozenset({"code-session", "code", "agent", "mcp"})
# Texts that reach agent clients never name the operator's commands (R45): an agent with a
# shell tool would otherwise run `orah resume` itself.
MUST_RESUME = "the operator must resume the arm"
OPERATOR_ONLY_RESUME = "only the operator can resume the arm"
LATCHED = f"stop is latched: {MUST_RESUME} before it can move again"
LATCHED_WATCHDOG = (
    "the motion watchdog tripped (no heartbeat while moving) and latched the stop: "
    f"{MUST_RESUME} before it can move again"
)

Status = Literal["done", "stopped", "rejected", "watchdog", "error"]


@dataclass
class MoveResult:
    status: Status
    reason: str = ""
    final_joints: dict[str, float] = field(default_factory=dict)
    # gripper tip (x, y, z metres, base frame) at final_joints, set by the daemon: a move that
    # is "done" can still land a little off its target, so this is where the tip really is
    tip_xyz: list[float] | None = None


class _Reject(Exception):
    pass


class _MoveFailed(Exception):
    """A backend call raised mid move; `hold_failed` if the best-effort hold raised too."""

    def __init__(self, cause: Exception, hold_failed: bool):
        super().__init__(str(cause))
        self.cause, self.hold_failed = cause, hold_failed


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
        self._halted = False  # stop latch, cleared only by resume()
        self._latch_reason = LATCHED
        self._latch_epoch = 0  # incremented by every stop, relax and watchdog trip
        self._resumable_epoch: int | None = None  # epoch of a stop that set a free latch
        self._latched_by: str | None = None
        self._relaxing = False
        self._last_written: dict[str, float] | None = None  # by the running move
        self._last_beat = time.monotonic()
        with self._io:  # connect leaves torque on (R16); make it explicit and known
            first = self.arm.read_joints()
            # the last commanded gripper opening; every move but gripper() keeps commanding it,
            # so a grasp is never loosened to the (blocked) read position
            self._cmd_gripper: float | None = first.get("gripper")
            self.arm.set_torque(True, gripper_goal=self._cmd_gripper)
            self._torque = True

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

    def _latch(self, by: str | None, reason: str = LATCHED) -> tuple[int, bool, str | None]:
        """Set the latch and bump the epoch; caller holds `_state`."""
        already = self._halted
        previous = self._latched_by if already else None
        self._halted = True
        self._latch_reason = reason
        self._latch_epoch += 1
        self._latched_by = by
        # a stop on top of an existing latch gets no resumable id: it cannot clear that latch
        self._resumable_epoch = self._latch_epoch if not already else None
        return self._latch_epoch, already, previous

    def stop(self, by: str | None = None) -> tuple[int, bool, str | None]:
        """Latch the stop and halt the running move (it returns `stopped` and holds).

        Returns `(stop_id, already_latched, previous_latched_by)`: the new latch epoch, whether
        the latch was set before this call, and who had set it. Waits up to STOP_WAIT_S for the move to halt; if a backend call
        hangs it returns anyway, with the latch set. Idle, it only sets the latch; torque is
        not changed.
        """
        with self._state:
            out = self._latch(by)
            if self._moving:
                self._stop.set()
        self._idle.wait(STOP_WAIT_S)
        return out

    def _halt_running(self) -> None:
        with self._state:
            if self._moving:
                self._stop.set()
        self._idle.wait(STOP_WAIT_S)

    def resume(self, stop_id: int | None = None) -> bool:
        """Clear the stop latch so moves are accepted again.

        With `stop_id`, clear only if that stop set the latch (it was not already latched)
        and no stop, relax or watchdog trip happened since; returns False (latch kept)
        otherwise. Without it, clear unconditionally.
        """
        with self._state:
            if self._halted and stop_id is not None and not (
                stop_id == self._resumable_epoch == self._latch_epoch
            ):
                return False
            self._halted = False
            self._latched_by = None
            return True

    @property
    def latched_by(self) -> str | None:
        with self._state:
            return self._latched_by if self._halted else None

    def relax(self, by: str | None = None) -> None:
        """Latch, stop, then disable torque.

        Blocks until it holds the move slot (re-signalling stop meanwhile), so no move can run
        or start in between; a hung backend call therefore blocks relax too, as does the
        backend lock. A move halted by relax does not re-enable torque. The latch stays set.
        """
        with self._state:
            self._latch(by)
            self._relaxing = True
        try:
            self._halt_running()
            while not self._slot.acquire(timeout=self.tick_s):
                with self._state:
                    if self._moving:
                        self._stop.set()
            try:
                with self._io:
                    self.arm.set_torque(False)
                    self._torque = False
            finally:
                self._slot.release()
        finally:
            with self._state:
                self._relaxing = False

    def heartbeat(self) -> None:
        with self._state:
            self._last_beat = time.monotonic()

    @property
    def moving(self) -> bool:
        with self._state:
            return self._moving

    @property
    def stop_latched(self) -> bool:
        with self._state:
            return self._halted

    def state(self) -> dict:
        with self._io:
            joints = self.arm.read_joints()
        pose = self.kin.fk(joints)
        with self._state:
            moving, torque, halted = self._moving, self._torque, self._halted
            reason = self._latch_reason if halted else None
            latched_by = self._latched_by if halted else None
        return {
            "joints": joints,
            "ee_pose": {"xyz": list(pose.xyz), "rpy": list(pose.rpy) if pose.rpy else None},
            "moving": moving,
            "torque": torque,
            "stop_latched": halted,
            "stop_reason": reason,
            "latched_by": latched_by,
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
            return MoveResult("rejected", "busy", self._read_or({}))
        try:
            with self._state:
                if self._halted:  # latched: nothing is planned or written
                    latched = self._latch_reason
                else:
                    latched = None
                    self._stop.clear()  # any later stop() sets _stop, since _moving is True
                    self._moving = True
                    self._idle.clear()
                    self._last_beat = time.monotonic()  # the watchdog counts from here
            if latched is not None:
                return MoveResult("stopped", latched, self._read_or({}))
            try:
                current = self._read()
            except Exception as exc:  # noqa: BLE001 - a bus failure is a result, not a 500
                return MoveResult("error", f"arm backend error reading the joints before the "
                                  f"move: {type(exc).__name__}: {exc}; nothing was written", {})
            with self._state:
                torque_on = self._torque
            if not torque_on or self._cmd_gripper is None:
                # limp (after relax) the gripper may have been moved by hand: re-sync, so
                # enabling torque again holds it where it is
                self._cmd_gripper = current.get("gripper")
            start = dict(current)
            if self._cmd_gripper is not None:
                start["gripper"] = self._cmd_gripper
            try:
                if not (math.isfinite(speed_scale) and speed_scale >= MIN_SPEED_SCALE):
                    raise _Reject(
                        f"speed_scale must be within [{MIN_SPEED_SCALE}, 1], got {speed_scale}"
                    )
                scale = min(1.0, float(speed_scale))
                goal = make_goal(start)
                self._check_goal(goal, start)
                if self.envelope.violation(start)[0] > 0:  # recovery: slow
                    scale = min(scale, RECOVERY_SPEED_SCALE)
                waypoints = self.envelope.plan(
                    start, goal, self.cfg.max_joint_speed_dps * scale,
                    tick_s=self.tick_s, ee_speed_scale=scale,
                )
                self.envelope.check_path(waypoints, start=start)
            except (_Reject, SafetyViolation) as exc:
                return MoveResult("rejected", str(exc), current)
            try:
                status = self._run(waypoints)
            except _MoveFailed as failed:  # a bus failure is a result, not a 500
                return self._backend_error(failed, current)
            if status == "watchdog":  # a lost client must not get its arm moved again
                with self._state:
                    self._latch("watchdog", LATCHED_WATCHDOG)
            return MoveResult(status, _REASONS[status], self._read())
        finally:
            with self._state:
                self._moving = False
                self._stop.clear()
                self._idle.set()
            self._slot.release()

    def _backend_error(self, failed: "_MoveFailed", current: dict[str, float]) -> MoveResult:
        """A single transient error leaves the latch alone; if the hold or the follow-up read
        fails too, the bus is likely gone and the stop latches (latched_by "backend", R50)."""
        err = f"{type(failed.cause).__name__}: {failed.cause}"
        try:
            final = self._read()
            read_failed = False
        except Exception:  # noqa: BLE001 - the bus may still be failing
            final, read_failed = current, True
        if not (failed.hold_failed or read_failed):
            return MoveResult("error", f"arm backend error during the move: {err}; the arm "
                              "holds at the last commanded waypoint", final)
        also = "the hold" if failed.hold_failed else "the follow-up read"
        reason = (f"arm backend error during the move ({err}) and {also} failed too; the "
                  f"arm may not be holding and the stop is latched: {MUST_RESUME} before it "
                  "can move again")
        with self._state:
            self._latch("backend", reason)
        return MoveResult("error", reason, final)

    def _read_or(self, fallback: dict[str, float]) -> dict[str, float]:
        try:
            return self._read()
        except Exception:  # noqa: BLE001 - the bus may still be failing
            return fallback

    def _run(self, waypoints: list[dict[str, float]]) -> Status:
        if self._stop.is_set():  # stopped while planning: nothing commanded yet
            return "stopped"
        try:
            return self._drive(waypoints)
        except Exception as exc:
            try:  # best effort: hold where the arm was last commanded
                self._hold(self._last_written)
                hold_failed = False
            except Exception:  # noqa: BLE001 - the original error is reported
                hold_failed = True
            raise _MoveFailed(exc, hold_failed) from exc

    def _drive(self, waypoints: list[dict[str, float]]) -> Status:
        self._last_written = None
        with self._io:
            if not self._torque:  # only after relax; re-enabling re-aligns the arm goals
                self.arm.set_torque(True, gripper_goal=self._cmd_gripper)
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
            last = self._last_written = wp
            self._cmd_gripper = wp.get("gripper", self._cmd_gripper)
        status = self._settle(last)
        if status == "done" and last is not None:
            status = self._correct(last)
        return status

    def _correct(self, target: dict[str, float]) -> Status:
        """Close the gap the servos leave under load (see CORRECT_MIN_DEG). The gripper is
        never corrected: a grasp is supposed to stop short. A correction whose command would
        leave the envelope is halved until it fits, or dropped; so is every correction of a
        move that ended outside the envelope (a recovery path)."""
        if self.envelope.violation(target)[0] > 0:
            return "done"
        offset = {j: 0.0 for j in target if j != "gripper"}
        for _ in range(CORRECT_PASSES):
            with self._io:
                now = self.arm.read_joints()
            err = {j: target[j] - now[j] for j in offset if j in now}
            if not any(abs(e) > CORRECT_MIN_DEG for e in err.values()):
                break
            for j, e in err.items():
                if abs(e) > CORRECT_MIN_DEG:
                    offset[j] = max(-CORRECT_MAX_DEG, min(CORRECT_MAX_DEG, offset[j] + e))
            cmd = None
            for shrink in (1.0, 0.5, 0.25):
                trial = dict(target)
                for j, o in offset.items():
                    lo, hi = self.limits.get(j, (-math.inf, math.inf))
                    trial[j] = max(lo, min(hi, target[j] + o * shrink))
                if self.envelope.violation(trial)[0] <= 0:
                    cmd = trial
                    break
            if cmd is None:
                break
            status = self._ramp(self._last_written or target, cmd)
            if status is not None:
                return status
            status = self._settle(cmd)
            if status != "done":
                return status
        return "done"

    def _ramp(self, start: dict[str, float], goal: dict[str, float]) -> Status | None:
        """Write `goal` in steps no faster than max_joint_speed_dps; a stop or a lost
        heartbeat holds where the ramp got to and returns its status."""
        step = self.cfg.max_joint_speed_dps * self.tick_s
        span = max(abs(goal[j] - start.get(j, goal[j])) for j in goal)
        n = max(1, math.ceil(span / step))
        for i in range(1, n + 1):
            self._stop.wait(self.tick_s)
            status = self._interrupted()
            if status is not None:
                self._hold(self._last_written)
                return status
            wp = {j: start.get(j, goal[j]) + (goal[j] - start.get(j, goal[j])) * i / n for j in goal}
            with self._io:
                self.arm.write_joints(wp)
            self._last_written = wp
        return None

    def _settle(self, last: dict[str, float] | None) -> Status:
        """After the last waypoint the servos are still catching up: wait until the arm joints
        stop changing (SETTLE_STILL_DEG between reads) or SETTLE_MAX_S passed, so the result's
        final joints, its tip and the next camera image show where the arm came to rest.
        A stop or a lost heartbeat still interrupts the wait."""
        if last is None:
            return "done"
        deadline = time.monotonic() + SETTLE_MAX_S
        with self._io:
            prev = self.arm.read_joints()
        while time.monotonic() < deadline:
            self._stop.wait(SETTLE_POLL_S)
            status = self._interrupted()
            if status is not None:
                self._hold(last)
                return status
            with self._io:
                now = self.arm.read_joints()
            if all(abs(now[j] - prev[j]) <= SETTLE_STILL_DEG for j in now
                   if j != "gripper" and j in prev):
                break
            prev = now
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
        """Hold at the last commanded waypoint: torque on (if off), then write it again.

        The waypoint goes straight to write_joints as the goal; there is no re-alignment to
        the present position.

        While relax() is running, torque is left alone (relax turns it off next).
        """
        with self._io:
            with self._state:
                relaxing = self._relaxing
            if not self._torque and not relaxing:
                self.arm.set_torque(True, gripper_goal=self._cmd_gripper)
                self._torque = True
            if last is not None:
                self.arm.write_joints(last)


_REASONS: dict[str, str] = {
    "done": "",
    "stopped": "stop requested; the arm holds at the last commanded waypoint (torque on)",
    "watchdog": "no heartbeat while moving; the arm holds at the last commanded waypoint "
    f"(torque on) and the stop is latched: {MUST_RESUME} before it can move again",
}
