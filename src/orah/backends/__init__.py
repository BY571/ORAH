"""Backend factories. Real backends are imported lazily."""

from orah.backends.base import ArmBackend, CameraBackend, CameraError
from orah.config import CameraCfg, RobotCfg

__all__ = ["ArmBackend", "CameraBackend", "CameraError", "make_arm", "make_camera"]


def make_arm(cfg: RobotCfg) -> ArmBackend:
    if cfg.backend == "fake":
        from orah.backends.fake import FakeArm

        return FakeArm(initial=cfg.home)
    from orah.backends.lerobot_arm import LeRobotArm

    return LeRobotArm(cfg)


def make_camera(name: str, cfg: CameraCfg) -> CameraBackend:
    if cfg.backend == "fake":
        from orah.backends.fake import FakeCamera

        return FakeCamera(name, shape=(cfg.height, cfg.width, 3))
    from orah.backends.opencv_camera import OpenCVCamera

    return OpenCVCamera(name, cfg)
