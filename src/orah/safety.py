"""Safety envelope: joint limits, table clearance and the workspace (box or sector), checked
along the path."""

import itertools
import math

import numpy as np

from orah.config import RobotCfg, WorkspaceSector
from orah.kinematics import ARM_JOINTS, PAN_AXIS_X_M, Kinematics

# Extra clearance above table_z + table_margin per tracked point: the elbow and wrist points
# are joint axes, but the STS3215 housings stick out about 2 cm around them.
CLEARANCE_M = {"elbow": 0.03, "wrist": 0.03, "gripper_tip": 0.0}

# Recovery from a start outside the envelope: deficits are normalised by these scales so a
# joint 10 deg past its limit counts like a point 1 cm below the table or outside the box.
JOINT_SCALE_DEG = 10.0
DISTANCE_SCALE_M = 0.01
RECOVERY_TOL = 1e-6
MAX_WAYPOINTS = 20000  # plan() refuses moves that would need more
RECOVERY_SPEED_SCALE = 0.25  # speed cap for a recovery move (applied by the controller)


# agent facing: names no operator command (R45)
RECOVERY_HEAD = (
    "arm is outside the safe envelope ({desc}): ask the operator to relax the arm, move it by "
    "hand into the workspace and resume it; or call home()"
)


def _outside(v: float, lo: float, hi: float) -> float:
    return max(0.0, lo - v, v - hi)


def workspace_terms(ws, tip) -> list[tuple[str, float, str, tuple[float, float]]]:
    """(key, metres outside (0.0 inside), what was measured, its range) per workspace term.

    A box has one term per axis. A sector has radius (horizontal distance from the turning
    axis), angle (the arc length outside the angle range, measured the short way round at the
    tip's radius) and z.
    """
    x, y, z = (float(v) for v in tip)
    if not isinstance(ws, WorkspaceSector):
        return [(a, _outside(v, *getattr(ws, a)), f"gripper_tip {a} {v:.3f} m", getattr(ws, a))
                for a, v in zip("xyz", (x, y, z), strict=True)]
    dx = x - PAN_AXIS_X_M
    flat = math.hypot(dx, y)
    r = flat if ws.z is not None else math.hypot(flat, z)  # no z: reach in 3D bounds height
    a = math.degrees(math.atan2(y, dx))
    out_deg = min(_outside(a + turn, *ws.angle) for turn in (-360.0, 0.0, 360.0))
    terms = [
        ("radius", _outside(r, *ws.radius), f"gripper_tip radius {r:.3f} m", ws.radius),
        ("angle", flat * math.radians(out_deg), f"gripper_tip angle {a:.1f} deg", ws.angle),
    ]
    if ws.z is not None:
        terms.append(("z", _outside(z, *ws.z), f"gripper_tip z {z:.3f} m", ws.z))
    return terms


def _kind(ws) -> str:
    return "sector" if isinstance(ws, WorkspaceSector) else "box"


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
        ee_speed_scale: float = 1.0,
    ) -> list[dict[str, float]]:
        """Linear joint interpolation; waypoints exclude `start` and end exactly at `goal`.

        Joints missing from `goal` keep their start value. Two caps hold: joint speed at
        cfg.max_joint_speed_dps (or less, per `max_speed_dps`) and gripper tip speed at
        cfg.max_ee_speed_mps * `ee_speed_scale` (the caller's speed scale, so slowing a move
        slows both caps); the tip cap slows a move by adding waypoints, never rejects it
        (SafetyViolation only if that needs more than MAX_WAYPOINTS). A non-positive or
        non-finite speed or tick raises ValueError.
        """
        if not (math.isfinite(max_speed_dps) and max_speed_dps > 0):
            raise ValueError(f"max_speed_dps must be finite and > 0, got {max_speed_dps}")
        if not (math.isfinite(tick_s) and tick_s > 0):
            raise ValueError(f"tick_s must be finite and > 0, got {tick_s}")
        goal = {**start, **goal}
        speed = min(max_speed_dps, self.cfg.max_joint_speed_dps)
        delta = max(abs(goal[n] - start[n]) for n in goal)
        n = max(1, math.ceil(delta / (speed * tick_s) - 1e-9))
        if not (math.isfinite(ee_speed_scale) and ee_speed_scale > 0):
            raise ValueError(f"ee_speed_scale must be finite and > 0, got {ee_speed_scale}")
        cap = self.cfg.max_ee_speed_mps * ee_speed_scale * tick_s  # max tip step per tick, metres
        while True:
            if n > MAX_WAYPOINTS:
                raise SafetyViolation(
                    f"move needs more than {MAX_WAYPOINTS} waypoints to keep the tip under "
                    f"{self.cfg.max_ee_speed_mps * ee_speed_scale} m/s"
                )
            wps = [
                {name: start[name] + (goal[name] - start[name]) * i / n for name in goal}
                for i in range(1, n + 1)
            ]
            tips = [np.asarray(self.kin.fk_points(w)["gripper_tip"]) for w in [start, *wps]]
            worst = max(float(np.linalg.norm(b - a)) for a, b in itertools.pairwise(tips))
            if worst <= cap:
                return wps
            n = max(n + 1, math.ceil(n * worst / cap))

    def deficits(self, wp: dict[str, float]) -> dict[str, tuple[float, str]]:
        """Every envelope term of `wp`: normalised deficit (0.0 when satisfied) and its text.

        One term per joint limit, per tracked point against its table limit and per workspace
        term of the tip (see workspace_terms). Degrees beyond a joint limit count /10, metres
        below a table limit or outside the workspace count /0.01.
        """
        for name in ARM_JOINTS:
            if name not in wp:
                raise SafetyViolation(f"missing joint {name}")
        out: dict[str, tuple[float, str]] = {}
        for name, value in wp.items():
            if name not in self.limits:
                raise SafetyViolation(f"unknown joint {name!r}")
            lo, hi = self.limits[name]
            if value > hi:
                out[f"joint:{name}"] = ((value - hi) / JOINT_SCALE_DEG, f"{name} {value:.1f} > {hi:.1f}")
            else:
                d = max(0.0, (lo - value) / JOINT_SCALE_DEG)
                out[f"joint:{name}"] = (d, f"{name} {value:.1f} < {lo:.1f}")
        floor = self.cfg.table_z + self.cfg.table_margin
        points = self.kin.fk_points(wp)
        for name, p in points.items():
            limit = floor + CLEARANCE_M[name]
            d = max(0.0, (limit - float(p[2])) / DISTANCE_SCALE_M)
            out[f"table:{name}"] = (d, f"{name} z {p[2]:.4f} m < {limit:.4f} m")
        for key, d, what, (lo, hi) in workspace_terms(self.cfg.workspace, points["gripper_tip"]):
            out[f"workspace:{key}"] = (d / DISTANCE_SCALE_M, f"{what} outside [{lo}, {hi}]")
        return out

    def violation(self, wp: dict[str, float]) -> tuple[float, str]:
        """The worst term of deficits(wp): (0.0, "") inside the envelope."""
        worst, desc = 0.0, ""
        for d, text in self.deficits(wp).values():
            if d > worst:
                worst, desc = d, text
        return float(worst), desc

    def check_path(
        self, waypoints: list[dict[str, float]], start: dict[str, float] | None = None
    ) -> None:
        """Check every waypoint. Input must be dense plan() output: only the given waypoints
        are tested, nothing between them, so sparse lists can hide a dip below the table.

        With `start` outside the envelope (recovery), a path that moves no arm joint is
        allowed. Otherwise each term of deficits() is checked on its own: a term satisfied at
        the start must stay satisfied at every waypoint, a violated term may never grow, and
        every term must be 0 at the goal. With `start` inside or None the strict per-waypoint
        rule applies.
        """
        if start is not None:
            v0, desc = self.violation(start)
            if v0 > 0:
                self._check_recovery(waypoints, start, desc)
                return
        self._check_strict(waypoints)

    def _check_recovery(
        self, waypoints: list[dict[str, float]], start: dict[str, float], desc: str
    ) -> None:
        if all(wp.get(n) == start[n] for wp in waypoints for n in ARM_JOINTS):
            return  # gripper only: the arm does not move
        head = RECOVERY_HEAD.format(desc=desc)
        prev = {k: d for k, (d, _) in self.deficits(start).items()}
        clean = {k for k, d in prev.items() if d == 0.0}
        for i, wp in enumerate(waypoints):
            terms = self.deficits(wp)
            for key, (d, what) in terms.items():
                if key in clean and d > 0:
                    raise SafetyViolation(f"{head}; this path adds a new violation ({what})", i)
                if d > prev[key] + RECOVERY_TOL:
                    raise SafetyViolation(f"{head}; this path makes it worse ({what})", i)
            prev = {k: d for k, (d, _) in terms.items()}
        left = [what for d, what in self.deficits(waypoints[-1]).values() if d > 0]
        if left:
            raise SafetyViolation(
                f"{head}; this path does not end inside it ({left[0]})", len(waypoints) - 1
            )

    def _check_strict(self, waypoints: list[dict[str, float]]) -> None:
        floor = self.cfg.table_z + self.cfg.table_margin
        ws, kind = self.cfg.workspace, _kind(self.cfg.workspace)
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
            for _, d, what, (lo, hi) in workspace_terms(ws, points["gripper_tip"]):
                if d > 0:
                    raise SafetyViolation(f"{what} outside workspace {kind} [{lo}, {hi}]", i)
