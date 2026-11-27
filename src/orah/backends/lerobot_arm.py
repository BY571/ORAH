"""Real SO-101 arm backend over lerobot's SOFollower (degrees, gripper 0..100)."""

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
        )
        self._robot = SOFollower(rcfg)

    def _not_calibrated(self) -> ConnectionError:
        return ConnectionError(
            f"robot {self.cfg.robot_id!r} on {self.cfg.port} is not calibrated "
            f"(no matching calibration file or motors disagree); run `orah setup`"
        )

    def connect(self) -> None:
        if not self._robot.calibration:
            raise self._not_calibrated()
        try:
            self._robot.connect(calibrate=False)
        except OSError as exc:
            raise ConnectionError(f"cannot open arm port {self.cfg.port}: {exc}") from exc
        if not self._robot.is_calibrated:
            self._robot.disconnect()
            raise self._not_calibrated()

    def disconnect(self) -> None:
        if self._robot.is_connected:
            self._robot.disconnect()

    def read_joints(self) -> dict[str, float]:
        obs = self._robot.get_observation()
        return {k.removesuffix(_SUFFIX): float(v) for k, v in obs.items() if k.endswith(_SUFFIX)}

    def write_joints(self, target: dict[str, float]) -> None:
        self._robot.send_action({f"{j}{_SUFFIX}": float(v) for j, v in target.items()})

    def set_torque(self, enabled: bool) -> None:
        bus = self._robot.bus
        if enabled:
            # Goal registers may hold a stale value; align them with the present pose first so
            # enabling torque holds the arm where it is instead of jumping.
            bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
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
