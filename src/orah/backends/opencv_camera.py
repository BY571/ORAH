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
    grab() returns the first frame that arrived after the call, waiting up to FRESH_TIMEOUT_S
    once the camera streams (FIRST_FRAME_TIMEOUT_S while no frame has arrived since open),
    reopens the device once if none comes, then raises CameraError.
    """

    FRESH_TIMEOUT_S = 0.5
    FIRST_FRAME_TIMEOUT_S = 4.0  # slow webcams take seconds after STREAMON
    JOIN_S = 2.0
    READ_TIMEOUT_MS = 1000  # a stalled device returns from read() instead of hanging
    # the old reader can hold the device until its last read() returns (up to READ_TIMEOUT_MS),
    # so a reopen right after a stall may find it busy: try a few times before giving up
    REOPEN_TRIES = 4
    REOPEN_WAIT_S = 0.4

    def __init__(self, name: str, cfg: CameraCfg):
        self.name = name
        self.cfg = cfg
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop: threading.Event | None = None  # one per reader thread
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
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.READ_TIMEOUT_MS)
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
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._reader, args=(cap, self._stop), name=f"orah-camera-{self.name}",
            daemon=True,
        )
        self._thread.start()

    def _reader(self, cap: cv2.VideoCapture, stop: threading.Event) -> None:
        # The reader owns its capture and is the only thread that releases it, after its last
        # read() returned: releasing a capture another thread is reading can crash OpenCV.
        try:
            while not stop.is_set():
                ok, frame = cap.read()
                if stop.is_set():
                    break
                if not (ok and frame is not None):
                    time.sleep(0.02)  # unplugged or failing: grab() times out and reopens
                    continue
                with self._fresh:
                    self._latest = (time.monotonic(), frame)
                    self._fresh.notify_all()
        finally:
            cap.release()

    def close(self) -> None:
        """Stop the reader and wait up to JOIN_S for it. The reader releases the capture when
        it exits; if the join times out (read() hung), it does so once that read returns."""
        stop, self._stop = self._stop, None
        thread, self._thread = self._thread, None
        self._cap = None
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(self.JOIN_S)

    def _wait_fresh(self, since: float) -> np.ndarray | None:
        with self._fresh:
            # nothing since open: a slow webcam may still be starting its stream
            wait = self.FIRST_FRAME_TIMEOUT_S if self._latest is None else self.FRESH_TIMEOUT_S
            deadline = time.monotonic() + wait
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
                for attempt in range(self.REOPEN_TRIES):
                    try:
                        self.open()
                        break
                    except CameraError as exc:
                        if attempt == self.REOPEN_TRIES - 1:
                            raise CameraError(
                                f"camera {self.name!r}: read failed and {self.REOPEN_TRIES} "
                                f"reopen attempts failed: {exc}"
                            ) from exc
                        time.sleep(self.REOPEN_WAIT_S)
            frame = self._wait_fresh(requested)
            if frame is None:
                raise CameraError(
                    f"camera {self.name!r}: no frame from {self.cfg.device} within "
                    f"{self.FIRST_FRAME_TIMEOUT_S} s of reopening it"
                )
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.cfg.rotation:
            rgb = cv2.rotate(rgb, _ROTATE[self.cfg.rotation])
        return np.ascontiguousarray(rgb)
