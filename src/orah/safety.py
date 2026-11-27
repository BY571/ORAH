"""Safety envelope: joint limits, table clearance and workspace box, checked along the path."""

import math

from orah.config import RobotCfg
from orah.kinematics import ARM_JOINTS, Kinematics

# Extra clearance above table_z + table_margin per tracked point: the elbow and wrist points
# are joint axes, but the STS3215 housings stick out about 2 cm around them.
CLEARANCE_M = {"elbow": 0.03, "wrist": 0.03, "gripper_tip": 0.0}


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

    def check_path(self, waypoints: list[dict[str, float]]) -> None:
        """Check every waypoint. Input must be dense plan() output: only the given waypoints
        are tested, nothing between them, so sparse lists can hide a dip below the table."""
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
