"""Safety envelope: joint limits, table clearance and workspace box, checked along the path."""

import math

from orah.config import RobotCfg
from orah.kinematics import Kinematics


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
        """Linear joint interpolation; waypoints exclude `start` and end exactly at `goal`."""
        delta = max((abs(goal[n] - start[n]) for n in goal), default=0.0)
        step = max_speed_dps * tick_s
        n = max(1, math.ceil(delta / step - 1e-9))
        return [
            {name: start[name] + (goal[name] - start[name]) * i / n for name in goal}
            for i in range(1, n + 1)
        ]

    def check_path(self, waypoints: list[dict[str, float]]) -> None:
        floor = self.cfg.table_z + self.cfg.table_margin
        box = self.cfg.workspace
        for i, wp in enumerate(waypoints):
            try:
                self.check_joints(wp)
            except SafetyViolation as exc:
                raise SafetyViolation(exc.reason, i) from None
            points = self.kin.fk_points(wp)
            for name, p in points.items():
                if p[2] < floor:
                    raise SafetyViolation(
                        f"{name} at z={p[2]:.3f} m is below the table limit {floor:.3f} m", i
                    )
            for axis, v in zip("xyz", points["gripper_tip"], strict=True):
                lo, hi = getattr(box, axis)
                if not lo <= v <= hi:
                    raise SafetyViolation(
                        f"gripper_tip {axis}={v:.3f} m outside workspace box [{lo}, {hi}]", i
                    )
