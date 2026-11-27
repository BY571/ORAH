"""OpenCV (V4L2) camera backend."""

import threading
import time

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
    """One V4L2 capture with a reader thread that always holds only the latest frame.

    A V4L2 capture queues several frames; read() then returns the oldest, so a grab after an
    idle period would show the scene from seconds ago. The driver queue is set to one frame and
    a reader thread drains it continuously, keeping the newest frame and when it arrived.
    grab() returns the first frame that arrived after the call (waiting up to
    FRESH_TIMEOUT_S), reopens the device once if none comes, then raises CameraError.
    """

    FRESH_TIMEOUT_S = 0.5
    JOIN_S = 2.0

    def __init__(self, name: str, cfg: CameraCfg):
        self.name = name
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._fresh = threading.Condition()
        self._latest: tuple[float, np.ndarray] | None = None  # (arrival monotonic time, BGR)
        self._reopen = threading.Lock()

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
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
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
        with self._fresh:
            self._latest = None
        self._running.set()
        self._thread = threading.Thread(
            target=self._reader, args=(cap,), name=f"orah-camera-{self.name}", daemon=True
        )
        self._thread.start()

    def _reader(self, cap: cv2.VideoCapture) -> None:
        while self._running.is_set():
            ok, frame = cap.read()
            if not (ok and frame is not None):
                time.sleep(0.02)  # unplugged or failing: grab() times out and reopens
                continue
            with self._fresh:
                self._latest = (time.monotonic(), frame)
                self._fresh.notify_all()

    def close(self) -> None:
        self._running.clear()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(self.JOIN_S)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _wait_fresh(self, since: float) -> np.ndarray | None:
        deadline = time.monotonic() + self.FRESH_TIMEOUT_S
        with self._fresh:
            while self._latest is None or self._latest[0] <= since:
                left = deadline - time.monotonic()
                if left <= 0 or self._cap is None:
                    return None
                self._fresh.wait(left)
            return self._latest[1]

    def grab(self) -> np.ndarray:
        requested = time.monotonic()
        frame = self._wait_fresh(requested) if self._cap is not None else None
        if frame is None:
            # one reopen attempt (unplug/replug, stale handle) before giving up
            with self._reopen:
                try:
                    self.open()
                except CameraError as exc:
                    raise CameraError(
                        f"camera {self.name!r}: read failed and reopen failed: {exc}"
                    ) from exc
            frame = self._wait_fresh(requested)
            if frame is None:
                raise CameraError(
                    f"camera {self.name!r}: no fresh frame from {self.cfg.device} within "
                    f"{self.FRESH_TIMEOUT_S} s"
                )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.cfg.rotation:
            rgb = cv2.rotate(rgb, _ROTATE[self.cfg.rotation])
        return np.ascontiguousarray(rgb)
