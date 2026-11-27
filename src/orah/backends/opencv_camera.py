"""OpenCV (V4L2) camera backend."""

import cv2
import numpy as np

from orah.backends.base import CameraError
from orah.config import CameraCfg

_ROTATE = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    -90: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class OpenCVCamera:
    def __init__(self, name: str, cfg: CameraCfg):
        self.name = name
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None

    def _device(self) -> str | int:
        d = self.cfg.device
        return int(d) if d.isdigit() else d

    def open(self) -> None:
        self.close()
        cap = cv2.VideoCapture(self._device(), cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise CameraError(f"camera {self.name!r}: cannot open {self.cfg.device}")
            if self.cfg.fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.cfg.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
            cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
            got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            if got != (self.cfg.width, self.cfg.height):
                raise CameraError(
                    f"camera {self.name!r}: {self.cfg.device} gave {got[0]}x{got[1]}, "
                    f"config asks {self.cfg.width}x{self.cfg.height}"
                )
        except BaseException:
            cap.release()
            raise
        self._cap = cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        return frame if ok and frame is not None else None

    def grab(self) -> np.ndarray:
        frame = self._read()
        if frame is None:
            # one reopen attempt (unplug/replug, stale handle) before giving up
            try:
                self.open()
            except CameraError as exc:
                raise CameraError(
                    f"camera {self.name!r}: read failed and reopen failed: {exc}"
                ) from exc
            frame = self._read()
            if frame is None:
                raise CameraError(
                    f"camera {self.name!r}: failed to read a frame from {self.cfg.device}"
                )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.cfg.rotation:
            rgb = cv2.rotate(rgb, _ROTATE[self.cfg.rotation])
        return np.ascontiguousarray(rgb)
