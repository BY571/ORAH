"""Fake arm and camera so everything except real motion is testable."""

import numpy as np

from orah.backends.base import CameraError

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

DEFAULT_LIMITS: dict[str, tuple[float, float]] = {
    "shoulder_pan": (-110.0, 110.0),
    "shoulder_lift": (-100.0, 100.0),
    "elbow_flex": (-100.0, 100.0),
    "wrist_flex": (-100.0, 100.0),
    "wrist_roll": (-160.0, 160.0),
    "gripper": (0.0, 100.0),
}


class FakeArm:
    def __init__(
        self,
        limits: dict | None = None,
        initial: dict | None = None,
        fail_connect: bool = False,
        gripper_block: float | None = None,
    ):
        """`gripper_block`: the gripper closes no further than this opening (an object sits
        between the fingers), so its read position differs from its command below it."""
        self._limits = dict(limits) if limits is not None else dict(DEFAULT_LIMITS)
        self.goal = {j: 0.0 for j in self._limits}  # the goal registers (last command)
        if initial:
            self.goal.update({k: float(v) for k, v in initial.items()})
        self._fail_connect = fail_connect
        self.gripper_block = gripper_block
        self.connected = False
        self.torque = False
        self.history: list[dict] = []

    def connect(self) -> None:
        if self._fail_connect:
            raise ConnectionError("fake arm: could not open serial port")
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def _require_connected(self) -> None:
        if not self.connected:
            raise ConnectionError("fake arm: not connected")

    def _present(self) -> dict[str, float]:
        present = dict(self.goal)
        if self.gripper_block is not None and "gripper" in present:
            present["gripper"] = max(present["gripper"], self.gripper_block)
        return present

    def read_joints(self) -> dict[str, float]:
        self._require_connected()
        return self._present()

    def write_joints(self, target: dict[str, float]) -> None:
        self._require_connected()
        unknown = set(target) - set(self.goal)
        if unknown:
            raise ValueError(f"unknown joints: {sorted(unknown)}")
        target = {k: float(v) for k, v in target.items()}
        self.history.append(dict(target))
        self.goal.update(target)

    def set_torque(self, enabled: bool, gripper_goal: float | None = None) -> None:
        """Like the real arm: enabling aligns the arm goals with the present pose and sets the
        gripper goal to `gripper_goal` (the present opening when None)."""
        self._require_connected()
        if enabled:
            present = self._present()
            gripper = present.get("gripper") if gripper_goal is None else float(gripper_goal)
            self.goal.update(present)
            if gripper is not None:
                self.goal["gripper"] = gripper
        self.torque = enabled

    def joint_limits(self) -> dict[str, tuple[float, float]]:
        return dict(self._limits)


class FakeCamera:
    def __init__(self, name: str, shape=(480, 640, 3), fail_after: int | None = None,
                 fail_open: bool = False):
        self.fail_open = fail_open
        self.name = name
        self.shape = tuple(shape)
        self.fail_after = fail_after
        self.frame = 0
        self.is_open = False

    def open(self) -> None:
        if self.fail_open:
            raise CameraError(f"camera {self.name!r}: could not open (fake failure)")
        self.is_open = True

    def close(self) -> None:
        self.is_open = False

    def grab(self) -> np.ndarray:
        if not self.is_open:
            raise CameraError(f"camera {self.name!r}: not open")
        if self.fail_after is not None and self.frame >= self.fail_after:
            raise CameraError(f"camera {self.name!r}: no frame (fake failure after {self.fail_after})")
        h, w, _ = self.shape
        seed = sum(self.name.encode()) % 256
        ys = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
        xs = np.linspace(0, 255, w, dtype=np.uint8)[None, :]
        img = np.empty(self.shape, dtype=np.uint8)
        img[..., 0] = ys
        img[..., 1] = xs
        img[..., 2] = seed
        # draw the frame counter as 16 bit blocks (white=1, black=0) in the top left
        for bit in range(16):
            on = (self.frame >> bit) & 1
            img[0:8, bit * 8 : bit * 8 + 8] = 255 if on else 0
        self.frame += 1
        return img
