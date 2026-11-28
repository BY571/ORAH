"""Forward and inverse kinematics for the SO-101, a thin wrapper over lerobot's placo solver.

Joints are degrees, positions meters in the robot base frame (x forward, y left, z up),
rotations roll/pitch/yaw radians (extrinsic x-y-z, i.e. R = Rz(yaw) Ry(pitch) Rx(roll)).
The gripper joint does not move any of the tracked frames and is ignored.
"""

import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lerobot.model.kinematics import RobotKinematics

from orah.so101 import PAN_AXIS_X_M

URDF_PATH = Path(__file__).parent / "assets" / "so101.urdf"

# Frame names in so101.urdf. The elbow frame sits on the elbow_flex axis, the wrist frame on
# the wrist_flex axis, and gripper_frame_link is the fixed tool point between the jaws.
ELBOW_FRAME = "lower_arm_link"
WRIST_FRAME = "wrist_link"
TIP_FRAME = "gripper_frame_link"
POINT_FRAMES = {"elbow": ELBOW_FRAME, "wrist": WRIST_FRAME, "gripper_tip": TIP_FRAME}

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
IK_TOLERANCE_M = 0.005
# (shoulder_lift, elbow_flex, wrist_flex) restarts tried when the seed does not converge
FALLBACK_POSTURES = [(-60, 60, 0), (-20, 40, 40), (20, 60, 20), (-80, 90, 30), (40, 20, 0)]
# The shoulder_pan axis sits PAN_AXIS_X_M in front of the base origin, and a positive pan
# swings the arm toward -y (so pan = atan2(-y, x - offset) points the arm at a target).
SHOULDER_LIFT_FRAME = "upper_arm_link"  # sits on the shoulder_lift axis


def fallback_pan_deg(xyz: tuple[float, float, float]) -> float:
    """Pan angle (degrees) that points the arm's vertical plane at `xyz`."""
    return float(np.degrees(np.arctan2(-xyz[1], xyz[0] - PAN_AXIS_X_M)))


def urdf_joint_limits(urdf_path: Path | str = URDF_PATH) -> dict[str, tuple[float, float]]:
    """Hard limits (degrees) of the arm joints from the URDF; the gripper (0-100) is excluded."""
    out = {}
    for joint in ET.parse(urdf_path).getroot().iter("joint"):
        name, limit = joint.get("name"), joint.find("limit")
        if name in ARM_JOINTS and limit is not None:
            lo, hi = float(limit.get("lower")), float(limit.get("upper"))
            out[name] = (float(np.degrees(lo)), float(np.degrees(hi)))
    return out


class IKError(Exception):
    pass


@dataclass(frozen=True)
class Pose:
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float] | None = None


def _rot(rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _rpy(m: np.ndarray) -> tuple[float, float, float]:
    pitch = float(np.arcsin(-np.clip(m[2, 0], -1.0, 1.0)))
    if abs(m[2, 0]) < 1 - 1e-9:
        return float(np.arctan2(m[2, 1], m[2, 2])), pitch, float(np.arctan2(m[1, 0], m[0, 0]))
    return float(np.arctan2(-m[1, 2], m[1, 1])), pitch, 0.0  # gimbal lock


class Kinematics:
    def __init__(self, urdf_path: Path | str = URDF_PATH):
        self._k = RobotKinematics(str(urdf_path), TIP_FRAME, list(ARM_JOINTS))
        # Position-only IK must not spin the (position-irrelevant) wrist roll to a limit, so it
        # solves over the other joints with wrist_roll held at the seed value.
        self._k4 = RobotKinematics(str(urdf_path), TIP_FRAME, list(ARM_JOINTS[:4]))
        for name in ("wrist_roll", "gripper"):
            self._k4.solver.mask_dof(name)  # the solver must not move these
        self._lock = threading.Lock()  # placo state is shared, so calls are serialized

    @staticmethod
    def _vec(joints: dict[str, float]) -> np.ndarray:
        return np.array([joints[n] for n in ARM_JOINTS], dtype=float)

    def fk(self, joints: dict[str, float]) -> Pose:
        with self._lock:
            t = self._k.forward_kinematics(self._vec(joints))
        return Pose(tuple(float(v) for v in t[:3, 3]), _rpy(t[:3, :3]))

    def fk_points(self, joints: dict[str, float]) -> dict[str, np.ndarray]:
        with self._lock:
            self._k.forward_kinematics(self._vec(joints))
            return {
                name: np.array(self._k.robot.get_T_world_frame(frame)[:3, 3])
                for name, frame in POINT_FRAMES.items()
            }

    def frame_xyz(self, joints: dict[str, float], frame: str) -> np.ndarray:
        """Position (metres, base frame) of any URDF frame at `joints`."""
        with self._lock:
            self._k.forward_kinematics(self._vec(joints))
            return np.array(self._k.robot.get_T_world_frame(frame)[:3, 3])

    def _solve(self, start: np.ndarray, t: np.ndarray, position_only: bool):
        if position_only:  # wrist_roll stays at the start value
            roll = float(start[4])
            self._k4.robot.set_joint("wrist_roll", np.deg2rad(roll))
            sol4 = self._k4.inverse_kinematics(
                start[:4], t, position_weight=1.0, orientation_weight=0.0, max_iters=50
            )
            sol = np.append(sol4, roll)
            self._k4.forward_kinematics(sol4)
            reached = self._k4.robot.get_T_world_frame(TIP_FRAME)[:3, 3]
        else:
            sol = self._k.inverse_kinematics(
                start, t, position_weight=1.0, orientation_weight=0.1, max_iters=50
            )
            reached = self._k.forward_kinematics(sol)[:3, 3]
        return sol, float(np.linalg.norm(reached - t[:3, 3]))

    def ik(
        self,
        target: Pose,
        seed: dict[str, float],
        limits: dict[str, tuple[float, float]] | None = None,
    ) -> dict[str, float]:
        """Joints reaching `target`; position only when `target.rpy` is None.

        The seed is tried first, then FALLBACK_POSTURES aimed at the target. With `limits`,
        the first converged candidate whose joints all lie within them is returned.
        """
        t = np.eye(4)
        t[:3, 3] = target.xyz
        if target.rpy is not None:
            t[:3, :3] = _rot(target.rpy)
        pan = fallback_pan_deg(target.xyz)
        starts = [self._vec(seed)]
        for lift, elbow, wflex in FALLBACK_POSTURES:
            starts.append(np.array([pan, lift, elbow, wflex, seed["wrist_roll"]], dtype=float))
        err, out_of_limits = float("inf"), None
        with self._lock:
            for start in starts:  # placo IK is local, so retry from other postures
                sol, e = self._solve(start, t, target.rpy is None)
                if not np.isfinite(e):
                    continue
                err = min(err, e)
                if e > IK_TOLERANCE_M:
                    continue
                out = {n: float(v) for n, v in zip(ARM_JOINTS, sol, strict=True)}
                bad = _outside(out, limits)
                if bad is None:
                    break
                out_of_limits = bad
            else:
                if out_of_limits is not None:
                    raise IKError(
                        f"target {target.xyz}: every solution is outside the joint limits "
                        f"({out_of_limits})"
                    )
                raise IKError(f"target {target.xyz} unreachable: residual {err * 1000:.1f} mm")
        if "gripper" in seed:
            out["gripper"] = seed["gripper"]
        return out


def _outside(joints: dict[str, float], limits: dict[str, tuple[float, float]] | None) -> str | None:
    """Description of the first joint outside `limits`, or None if all are within."""
    for name, value in joints.items():
        if limits and name in limits:
            lo, hi = limits[name]
            if not lo <= value <= hi:
                return f"{name} = {value:.1f} not in [{lo:.1f}, {hi:.1f}]"
    return None
