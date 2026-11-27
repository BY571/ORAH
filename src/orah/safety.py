"""Safety envelope: joint limits, table clearance and workspace box, checked along the path."""

import math

from orah.config import RobotCfg
from orah.kinematics import ARM_JOINTS, Kinematics

# Extra clearance above table_z + table_margin per tracked point: the elbow and wrist points
# are joint axes, but the STS3215 housings stick out about 2 cm around them.
CLEARANCE_M = {"elbow": 0.03, "wrist": 0.03, "gripper_tip": 0.0}

# Recovery from a start outside the envelope: deficits are normalised by these scales so a
# joint 10 deg past its limit counts like a point 1 cm below the table or outside the box.
JOINT_SCALE_DEG = 10.0
DISTANCE_SCALE_M = 0.01
RECOVERY_TOL = 1e-6
RECOVERY_SPEED_SCALE = 0.25  # speed cap for a recovery move (applied by the controller)


class SafetyViolation(Exception):
    def __init__(self, reason: str, waypoint_index: int = 0):
        super().__init__(f"{reason} (waypoint {waypoint_index})")
        self.reason = reason
        self.waypoint_index = waypoint_index


class Envelope:
    def __init__(self, cfg: RobotCfg, kin: Kinematics, limits: dict[str, tuple[float, float]]):
        self.cfg = cfg
        self.kin = kin
        self.limits = limits

    def check_joints(self, j: dict[str, float]) -> None:
        for name, value in j.items():
            if name not in self.limits:
                raise SafetyViolation(f"unknown joint {name!r}")
            lo, hi = self.limits[name]
            if not lo <= value <= hi:
                raise SafetyViolation(f"joint {name} = {value:.1f} outside limits [{lo}, {hi}]")

    def plan(
        self,
        start: dict[str, float],
        goal: dict[str, float],
        max_speed_dps: float,
        tick_s: float = 0.02,
    ) -> list[dict[str, float]]:
        """Linear joint interpolation; waypoints exclude `start` and end exactly at `goal`.

        Joints missing from `goal` keep their start value. Speed is capped at
        cfg.max_joint_speed_dps; a non-positive or non-finite speed or tick raises ValueError.
        """
        if not (math.isfinite(max_speed_dps) and max_speed_dps > 0):
            raise ValueError(f"max_speed_dps must be finite and > 0, got {max_speed_dps}")
        if not (math.isfinite(tick_s) and tick_s > 0):
            raise ValueError(f"tick_s must be finite and > 0, got {tick_s}")
        goal = {**start, **goal}
        speed = min(max_speed_dps, self.cfg.max_joint_speed_dps)
        delta = max(abs(goal[n] - start[n]) for n in goal)
        n = max(1, math.ceil(delta / (speed * tick_s) - 1e-9))
        return [
            {name: start[name] + (goal[name] - start[name]) * i / n for name in goal}
            for i in range(1, n + 1)
        ]

    def violation(self, wp: dict[str, float]) -> tuple[float, str]:
        """Normalised size of the worst envelope violation of `wp` (0.0 inside) and its name.

        Degrees beyond a joint limit count /10, metres below a point's table limit or outside
        the workspace box count /0.01.
        """
        for name in ARM_JOINTS:
            if name not in wp:
                raise SafetyViolation(f"missing joint {name}")
        worst, desc = 0.0, ""

        def note(v: float, d: str) -> None:
            nonlocal worst, desc
            if v > worst:
                worst, desc = v, d

        for name, value in wp.items():
            if name not in self.limits:
                raise SafetyViolation(f"unknown joint {name!r}")
            lo, hi = self.limits[name]
            note((value - hi) / JOINT_SCALE_DEG, f"{name} {value:.1f} > {hi:.1f}")
            note((lo - value) / JOINT_SCALE_DEG, f"{name} {value:.1f} < {lo:.1f}")
        floor = self.cfg.table_z + self.cfg.table_margin
        points = self.kin.fk_points(wp)
        for name, p in points.items():
            limit = floor + CLEARANCE_M[name]
            note((limit - p[2]) / DISTANCE_SCALE_M, f"{name} z {p[2]:.3f} m < {limit:.3f} m")
        for axis, v in zip("xyz", points["gripper_tip"], strict=True):
            lo, hi = getattr(self.cfg.workspace, axis)
            out = max(lo - v, v - hi)
            note(out / DISTANCE_SCALE_M, f"gripper_tip {axis} {v:.3f} m outside [{lo}, {hi}]")
        return float(worst), desc

    def check_path(
        self, waypoints: list[dict[str, float]], start: dict[str, float] | None = None
    ) -> None:
        """Check every waypoint. Input must be dense plan() output: only the given waypoints
        are tested, nothing between them, so sparse lists can hide a dip below the table.

        With `start` outside the envelope (recovery), a path that moves no arm joint is
        allowed, and otherwise the violation must never grow, must reach 0 at the goal and
        stay 0 once reached. With `start` inside or None the strict per-waypoint rule applies.
        """
        if start is not None:
            v0, desc = self.violation(start)
            if v0 > 0:
                self._check_recovery(waypoints, start, v0, desc)
                return
        self._check_strict(waypoints)

    def _check_recovery(
        self, waypoints: list[dict[str, float]], start: dict[str, float], v0: float, desc: str
    ) -> None:
        if all(wp.get(n) == start[n] for wp in waypoints for n in ARM_JOINTS):
            return  # gripper only: the arm does not move
        head = (
            f"arm is outside the safe envelope ({desc}): move it by hand into the workspace "
            "or call home()"
        )
        prev, reached = v0, False
        for i, wp in enumerate(waypoints):
            v, what = self.violation(wp)
            if reached and v > 0:
                raise SafetyViolation(f"{head}; this path leaves the envelope again ({what})", i)
            if v > prev + RECOVERY_TOL:
                raise SafetyViolation(f"{head}; this path gets worse ({what})", i)
            reached = reached or v == 0
            prev = v
        if not reached:
            raise SafetyViolation(f"{head}; this path does not end inside it", len(waypoints) - 1)

    def _check_strict(self, waypoints: list[dict[str, float]]) -> None:
        floor = self.cfg.table_z + self.cfg.table_margin
        box = self.cfg.workspace
        for i, wp in enumerate(waypoints):
            for name in ARM_JOINTS:
                if name not in wp:
                    raise SafetyViolation(f"missing joint {name}", i)
            try:
                self.check_joints(wp)
            except SafetyViolation as exc:
                raise SafetyViolation(exc.reason, i) from None
            points = self.kin.fk_points(wp)
            for name, p in points.items():
                limit = floor + CLEARANCE_M[name]
                if p[2] < limit:
                    raise SafetyViolation(
                        f"{name} at z={p[2]:.3f} m is below the table limit {limit:.3f} m", i
                    )
            for axis, v in zip("xyz", points["gripper_tip"], strict=True):
                lo, hi = getattr(box, axis)
                if not lo <= v <= hi:
                    raise SafetyViolation(
                        f"gripper_tip {axis}={v:.3f} m outside workspace box [{lo}, {hi}]", i
                    )
