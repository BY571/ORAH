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
        return joints

    def write_joints(self, target: dict[str, float]) -> None:
        self._robot.send_action({f"{j}{_SUFFIX}": float(v) for j, v in target.items()})

    def set_torque(self, enabled: bool) -> None:
        bus = self._robot.bus
        if enabled:
            # Goal registers may hold a stale value; align them with the present pose first so
            # enabling torque holds the arm where it is instead of jumping.
            self._align_goal()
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
            limits[name] = ((cal.range_min - mid) * 360 / res, (cal.range_max - mid) * 360 / res)
        return limits
