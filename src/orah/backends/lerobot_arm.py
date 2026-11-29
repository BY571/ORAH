"""Real SO-101 arm backend over lerobot's SOFollower (degrees, gripper 0..100)."""

import contextlib

from lerobot.robots.so_follower import SOFollower
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

from orah.config import RobotCfg

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_SUFFIX = ".pos"


class LeRobotArm:
    def __init__(self, cfg: RobotCfg):
        self.cfg = cfg
        rcfg = SOFollowerRobotConfig(
            port=cfg.port,
            id=cfg.robot_id,
            calibration_dir=cfg.calibration_dir,
            use_degrees=True,
            cameras={},
            disable_torque_on_disconnect=False,  # orahd exit must leave the arm holding (R23)
        )
        self._robot = SOFollower(rcfg)
        self._offset = dict(cfg.joint_offsets)

    def _not_calibrated(self) -> ConnectionError:
        return ConnectionError(
            f"robot {self.cfg.robot_id!r} on {self.cfg.port} is not calibrated "
            f"(no matching calibration file or motors disagree); run `orah setup`"
        )

    def connect(self) -> None:
        """Open the bus, verify calibration, and end with torque on, holding the present pose.

        Order matters: SOFollower.configure() re-enables torque on exit, so the goal position is
        aligned with the present position (torque off) before it runs.
        """
        port = self.cfg.port
        robot = self._robot
        try:
            if not robot.calibration:
                raise self._not_calibrated()
            robot.bus.connect()
            if not robot.is_calibrated:
                raise self._not_calibrated()
            robot.bus.disable_torque()
            self._align_goal()
            robot.configure()
        except (OSError, RuntimeError) as exc:  # ConnectionError is an OSError
            self._safe_disconnect()
            if isinstance(exc, ConnectionError) and port in str(exc):
                raise
            raise ConnectionError(f"cannot connect to arm on {port}: {exc}") from exc

    def _align_goal(self) -> None:
        bus = self._robot.bus
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))

    def _safe_disconnect(self) -> None:
        # best effort cleanup while the caller reports the real error
        with contextlib.suppress(Exception):
            if self._robot.is_connected:
                self._robot.disconnect()

    def disconnect(self) -> None:
        if self._robot.is_connected:
            self._robot.disconnect()

    def read_joints(self) -> dict[str, float]:
        obs = self._robot.get_observation()
        joints = {k.removesuffix(_SUFFIX): float(v) for k, v in obs.items() if k.endswith(_SUFFIX)}
        missing = [j for j in JOINTS if j not in joints]
        if missing:
            raise RuntimeError(f"arm read is missing joints: {missing}")
        return {j: v + self._offset.get(j, 0.0) for j, v in joints.items()}

    def write_joints(self, target: dict[str, float]) -> None:
        self._robot.send_action(
            {f"{j}{_SUFFIX}": float(v) - self._offset.get(j, 0.0) for j, v in target.items()}
        )

    def set_torque(self, enabled: bool, gripper_goal: float | None = None) -> None:
        """Enable or disable torque on every motor.

        Enabling first aligns the goal registers (they may hold a stale value) so the arm holds
        where it is instead of jumping. With `gripper_goal`, the arm joints are aligned with the
        present pose and the gripper goal is set to `gripper_goal` (the last commanded opening):
        a gripper blocked on an object reads wider than its command, and aligning it to that
        read would loosen the grasp.
        """
        bus = self._robot.bus
        if enabled:
            if gripper_goal is None:
                self._align_goal()
            else:
                arm = [j for j in JOINTS if j != "gripper"]
                goal = dict(bus.sync_read("Present_Position", arm))
                goal["gripper"] = float(gripper_goal)
                bus.sync_write("Goal_Position", goal)
            bus.enable_torque()
        else:
            bus.disable_torque()

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        bus = self._robot.bus
        limits: dict[str, tuple[float, float]] = {}
        for name, cal in self._robot.calibration.items():
            if name == "gripper":
                limits[name] = (0.0, 100.0)
                continue
            # lerobot DEGREES mode: deg = (raw - mid) * 360 / (resolution - 1)
            mid = (cal.range_min + cal.range_max) / 2
            res = bus.resolution(bus.motors[name].model) - 1
            off = self._offset.get(name, 0.0)
            limits[name] = ((cal.range_min - mid) * 360 / res + off,
                            (cal.range_max - mid) * 360 / res + off)
        return limits
