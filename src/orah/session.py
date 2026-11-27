"""Persistent Python code session: the kernel behind the agent's `run_python` tool.

State persists between cells. `robot`, `cams`, `np`, `cv2` and `show(img)` are preloaded;
images passed to `show` (and any other `image/png` display output) come back in
`ExecResult.images`. The skill library's `skills/` folder is on `sys.path`, so
`from orah_lib import name` works, and newly saved or overwritten skills are picked up on the
next cell.

Timeouts: the session POSTs `/stop` (halt and hold, latched), then interrupts the kernel; a
kernel that does not answer the interrupt within 5 s is restarted. Because that stop is
automatic, the session POSTs `/resume` before its next cell. A stop the operator latched
while no timeout happened is never cleared here.

Every agent cell is logged through the daemon as a `code` event (stored as `client.code`)
with `{seq, code, timed_out, error}`. orahd has no endpoint that writes `<run>/code/<seq>.py`,
so the event log is the only record of the code.
"""

from __future__ import annotations

import base64
import os
import queue
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

import cv2
import httpx
import numpy as np
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager

from orah import paths

__all__ = ["CodeSession", "ExecResult"]

INTERRUPT_GRACE_S = 5.0
STARTUP_TIMEOUT_S = 60.0
_POLL_S = 0.2
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")

_STARTUP = '''
import sys as _orah_sys
_orah_sys.path.insert(0, {skills!r})
del _orah_sys
import numpy as np
import cv2
from orah import Robot, Cameras
robot = Robot({url!r}, run_id={run_id!r}, client="code")
cams = Cameras({url!r}, run_id={run_id!r}, client="code")


def show(img):
    """Show an RGB uint8 image of shape (H, W, 3) to the model."""
    import base64
    from IPython.display import display

    a = np.asarray(img)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise TypeError(
            f"show() needs an RGB uint8 array of shape (H, W, 3), got {{a.dtype}} {{a.shape}}"
        )
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    display({{"image/png": base64.b64encode(buf.tobytes()).decode("ascii")}}, raw=True)
'''

# Drop the cached skill package so saved and overwritten skills import fresh.
_REFRESH_LIB = '''
def _orah_refresh_lib():
    import importlib
    import sys
    for m in [m for m in sys.modules if m == "orah_lib" or m.startswith("orah_lib.")]:
        del sys.modules[m]
    importlib.invalidate_caches()
_orah_refresh_lib()
del _orah_refresh_lib
'''


@dataclass
class ExecResult:
    stdout: str
    error: str | None
    images: list[np.ndarray] = field(default_factory=list)
    timed_out: bool = False


class _SpecManager(KernelSpecManager):
    """Always launch ipykernel on this interpreter, whatever kernelspecs the user installed."""

    def get_kernel_spec(self, kernel_name: str) -> KernelSpec:
        return KernelSpec(
            argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="orah",
            language="python",
            interrupt_mode="signal",
        )


class _Outcome:
    def __init__(self) -> None:
        self.out: list[str] = []
        self.images: list[np.ndarray] = []
        self.error: str | None = None
        self.status = "running"  # -> done, timeout, died
        self.msg_id = ""


class CodeSession:
    def __init__(self, daemon_url: str, run_id: str | None, timeout_s: float = 60.0):
        self.daemon_url = daemon_url.rstrip("/")
        self.run_id = run_id
        self.timeout_s = timeout_s
        self._km: KernelManager | None = None
        self._kc = None
        self._seq = 0
        self._resume_pending = False  # our own timeout stop, to clear before the next cell
        self._lib_sig = None
        headers = {"X-Orah-Client": "code-session"}
        if run_id:
            headers["X-Orah-Run"] = run_id
        self._http = httpx.Client(base_url=self.daemon_url, headers=headers, timeout=10.0)

    # ---- lifecycle ------------------------------------------------------------------------

    def start(self) -> None:
        if self._km is not None:
            raise RuntimeError("session already started")
        self._launch()

    def restart(self) -> None:
        """Fresh kernel: all variables are lost, the preloads come back."""
        self._kill()
        self._launch()

    def shutdown(self) -> None:
        self._kill()
        self._http.close()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    # ---- running code ---------------------------------------------------------------------

    def run(self, code: str, timeout_s: float | None = None) -> ExecResult:
        if self._km is None:
            raise RuntimeError("session not started")
        timeout = self.timeout_s if timeout_s is None else timeout_s
        notes: list[str] = []
        if self._resume_pending:
            try:
                self._post("/resume")
                self._resume_pending = False
            except httpx.HTTPError as exc:
                notes.append(f"could not resume after the last timeout stop: {exc}")
        sig = self._library_signature()
        if sig != self._lib_sig:
            self._lib_sig = sig
            self._execute(_REFRESH_LIB, STARTUP_TIMEOUT_S, silent=True)

        self._seq += 1
        res = self._execute(code, timeout)
        timed_out = res.status == "timeout"
        if timed_out:
            res.error = self._handle_timeout(res, timeout)
        elif res.status == "died":
            res.error = self._handle_death()
        error = "\n".join([*notes, res.error] if res.error else notes) or None
        self._log_cell(self._seq, code, timed_out, error)
        return ExecResult("".join(res.out), error, res.images, timed_out)

    # ---- internals ------------------------------------------------------------------------

    def _launch(self) -> None:
        env = dict(os.environ)
        env.pop("ORAH_RUN_ID", None)
        if self.run_id:
            env["ORAH_RUN_ID"] = self.run_id
        env["ORAH_URL"] = self.daemon_url
        # the kernel imports the same orah package as this process
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)
        km = KernelManager(kernel_name="orah", kernel_spec_manager=_SpecManager())
        km.start_kernel(env=env)
        self._km = km
        try:
            kc = km.blocking_client()
            kc.start_channels()
            self._kc = kc
            kc.wait_for_ready(timeout=STARTUP_TIMEOUT_S)
            startup = _STARTUP.format(
                skills=str(paths.library_dir() / "skills"),
                url=self.daemon_url,
                run_id=self.run_id,
            )
            res = self._execute(startup, STARTUP_TIMEOUT_S, silent=True)
            if res.status != "done" or res.error:
                raise RuntimeError(f"code session startup failed: {res.error or res.status}")
        except BaseException:
            self._kill()
            raise
        self._lib_sig = self._library_signature()

    def _kill(self) -> None:
        kc, km = self._kc, self._km
        self._kc = self._km = None
        if kc is not None:
            kc.stop_channels()
        if km is not None:
            try:
                km.shutdown_kernel(now=True)
            except Exception as exc:  # noqa: BLE001 - teardown of a dead or half started kernel
                warnings.warn(f"orah: kernel shutdown: {exc}", stacklevel=2)

    def _execute(self, code: str, timeout_s: float, silent: bool = False) -> _Outcome:
        res = _Outcome()
        res.msg_id = msg_id = self._kc.execute(code, silent=silent, store_history=not silent,
                                  allow_stdin=False)
        self._collect(res, msg_id, time.monotonic() + timeout_s)
        if res.status == "running":
            res.status = "timeout"
        return res

    def _collect(self, res: _Outcome, msg_id: str, deadline: float) -> None:
        """Read the cell's output until it is idle (status done), the deadline, or death."""
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return
            try:
                msg = self._kc.get_iopub_msg(timeout=min(_POLL_S, left))
            except queue.Empty:
                if not self._km.is_alive():
                    res.status = "died"
                    return
                continue
            if msg.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = msg["msg_type"], msg["content"]
            if kind == "stream":
                res.out.append(content.get("text", ""))
            elif kind in ("execute_result", "display_data"):
                data = content.get("data", {})
                png = data.get("image/png")
                if png is not None:
                    img = _decode_png(png)
                    if img is not None:
                        res.images.append(img)
                elif "text/plain" in data:
                    text = data["text/plain"]
                    res.out.append(text if text.endswith("\n") else text + "\n")
            elif kind == "error":
                tb = content.get("traceback") or []
                text = "\n".join(tb) if tb else f"{content.get('ename')}: {content.get('evalue')}"
                res.error = _ANSI.sub("", text)
            elif kind == "status" and content.get("execution_state") == "idle":
                res.status = "done"
                return

    def _handle_timeout(self, res: _Outcome, timeout: float) -> str:
        parts = [f"timed out after {timeout:g} s: the code was interrupted"]
        try:  # stop first: halting the arm matters more than the kernel
            self._post("/stop")
            self._resume_pending = True
            parts.append("the arm was stopped and holds (moves resume on the next cell)")
        except httpx.HTTPError as exc:
            parts.append(f"WARNING: could not stop the arm: {exc}")
        self._km.interrupt_kernel()
        res.status = "running"
        res.error = None
        self._collect(res, res.msg_id, time.monotonic() + INTERRUPT_GRACE_S)
        if res.status != "done":
            self.restart()
            parts.append(
                "the kernel did not respond to the interrupt and was restarted, "
                "so all variables are lost"
            )
        return "; ".join(parts)

    def _handle_death(self) -> str:
        msg = "the Python kernel died and was restarted, so all variables are lost"
        try:  # its heartbeats are gone; halt any move it left behind
            self._post("/stop")
            self._resume_pending = True
        except httpx.HTTPError as exc:
            msg += f"; WARNING: could not stop the arm: {exc}"
        self.restart()
        return msg

    def _post(self, path: str, json: dict | None = None) -> None:
        resp = self._http.post(path, json=json)
        resp.raise_for_status()

    def _log_cell(self, seq: int, code: str, timed_out: bool, error: str | None) -> None:
        payload = {"seq": seq, "code": code, "timed_out": timed_out, "error": error}
        try:
            self._post("/events", {"kind": "code", "payload": payload})
        except httpx.HTTPError as exc:
            warnings.warn(f"orah: could not log code cell {seq}: {exc}", stacklevel=3)

    @staticmethod
    def _library_signature():
        try:
            st = (paths.library_dir() / "index.json").stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_ino, st.st_size)


def _decode_png(data) -> np.ndarray | None:
    try:
        raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
    except ValueError:
        return None
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
