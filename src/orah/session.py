"""Persistent Python code session: the kernel behind the agent's `run_python` tool.

State persists between cells. `robot`, `cams`, `np`, `cv2` and `show(img)` are preloaded
(also as builtins, so saved skills see them without importing); images passed to `show` (and any other `image/png` display output) come back in
`ExecResult.images`. The skill library's `skills/` folder is on `sys.path`, so
`from orah_lib import name` works, and newly saved or overwritten skills are picked up on the
next cell.

Timeouts: the session POSTs `/stop` (halt and hold, latched), then interrupts the kernel; a
kernel that does not answer the interrupt within 5 s is restarted. Because that stop is
automatic, the session resumes it before its next cell, with the `stop_id` its `/stop`
returned: the daemon refuses when anyone stopped, relaxed or tripped the watchdog since
(R28), and the session never resumes a latch that was already set when it stopped.

Limits per cell (R29): stdout 50 kB and error 20 kB (head and tail kept), 8 images, 5 MB per
PNG. The kernel runs in `workdir` (`<data>/scratch/<run id or session-...>`) with secrets
removed from its environment (R30).

Every agent cell is logged through the daemon as a `code` event (stored as `client.code`)
with `{seq, code, timed_out, error}`. orahd has no endpoint that writes `<run>/code/<seq>.py`,
so the event log is the only record of the code.
"""

from __future__ import annotations

import base64
import os
import queue
import re
import secrets
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Self

import cv2
import httpx
import numpy as np
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpec, KernelSpecManager

from orah import paths
from orah.config import ConfigError, load_config

__all__ = ["CodeSession", "ExecResult"]

INTERRUPT_GRACE_S = 5.0
STARTUP_TIMEOUT_S = 60.0
_POLL_S = 0.2
MAX_STDOUT = 50_000
MAX_ERROR = 20_000
MAX_IMAGES = 8
MAX_PNG_BYTES = 5_000_000
from orah.secrets import SECRET_SUFFIXES as _SECRET_SUFFIXES
from orah.secrets import redact

OPERATOR_STOPPED = "the operator stopped the arm; the operator must resume the arm"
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


# saved skills are modules of their own: make the preloads visible inside them too
import builtins as _orah_builtins
for _orah_name in ("robot", "cams", "show", "np", "cv2"):
    setattr(_orah_builtins, _orah_name, globals()[_orah_name])
del _orah_builtins, _orah_name


# after every cell: one line on the moves that were not done, even if the code ignored them
def _orah_after_cell(_result=None):
    from orah.sdk import cell_move_summary
    line = cell_move_summary()
    if line:
        print(line)
get_ipython().events.register("post_run_cell", _orah_after_cell)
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


class _Capped:
    """Text buffer that keeps the first and last `limit / 2` characters."""

    def __init__(self, limit: int) -> None:
        self.half = limit // 2
        self.head = ""
        self.tail = ""
        self.total = 0

    def add(self, text: str) -> None:
        self.total += len(text)
        room = self.half - len(self.head)
        if room > 0:
            self.head += text[:room]
            text = text[room:]
        if text:
            self.tail = (self.tail + text)[-self.half:]

    def text(self) -> str:
        dropped = self.total - len(self.head) - len(self.tail)
        if dropped <= 0:
            return self.head + self.tail
        return f"{self.head}\n[... {dropped} chars truncated]\n{self.tail}"


def _cap(text: str, limit: int) -> str:
    buf = _Capped(limit)
    buf.add(text)
    return buf.text()


class _Outcome:
    def __init__(self) -> None:
        self.out = _Capped(MAX_STDOUT)
        self.images: list[np.ndarray] = []
        self.images_dropped = 0
        self.notes: list[str] = []
        self.error: str | None = None
        self.traceback: list[str] = []
        self.status = "running"  # -> done, timeout, died
        self.msg_id = ""


class CodeSession:
    def __init__(
        self,
        daemon_url: str,
        run_id: str | None,
        timeout_s: float = 60.0,
        drop_env: set[str] | None = None,
    ):
        if run_id is not None and (Path(run_id).name != run_id or run_id in (".", "..")):
            raise ValueError(f"invalid run id: {run_id!r}")
        self.daemon_url = daemon_url.rstrip("/")
        self.run_id = run_id
        self.timeout_s = timeout_s
        self.drop_env = set(drop_env or ())
        name = run_id or f"session-{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
        self._default_workdir = paths.data_dir() / "scratch" / name
        self.workdir = self._default_workdir
        self.start_error: str | None = None  # why the kernel failed to start, if it did
        self._lock = threading.RLock()  # serialises run / restart / set_run_id
        self._km: KernelManager | None = None
        self._kc = None
        self._seq = 0
        self._own_stop: int | None = None  # stop_id of our own automatic stop, to resume
        self._lib_sig = None
        headers = {"X-Orah-Client": "code-session"}
        if run_id:
            headers["X-Orah-Run"] = run_id
        self._http = httpx.Client(base_url=self.daemon_url, headers=headers, timeout=10.0)

    # ---- lifecycle ------------------------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._km is not None:
                raise RuntimeError("session already started")
            try:
                self._launch()
            except Exception as exc:
                self.start_error = str(exc)
                raise
            self.start_error = None

    def restart(self) -> None:
        """Fresh kernel: all variables are lost, the preloads come back."""
        with self._lock:
            self._kill()
            self._launch()

    def set_run_id(self, run_id: str | None) -> None:
        """Log to `run_id` from now on: new daemon header, fresh kernel with ORAH_RUN_ID set and
        its working directory moved to scratch/<run_id> (None goes back to the session folder)."""
        if run_id is not None and (Path(run_id).name != run_id or run_id in (".", "..")):
            raise ValueError(f"invalid run id: {run_id!r}")
        with self._lock:
            self.run_id = run_id
            if run_id:
                self._http.headers["X-Orah-Run"] = run_id
                self.workdir = paths.data_dir() / "scratch" / run_id
            else:
                self._http.headers.pop("X-Orah-Run", None)
                self.workdir = self._default_workdir
            if self._km is not None:
                self.restart()

    def interrupt(self) -> None:
        """Interrupt the running cell now, from any thread (run() holds the lock); the cell
        returns with a KeyboardInterrupt error and the session stays usable."""
        km = self._km
        if km is None:
            return
        try:
            km.interrupt_kernel()
        except Exception as exc:  # noqa: BLE001 - kernel gone: nothing is running
            warnings.warn(f"orah: kernel interrupt: {exc}", stacklevel=2)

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
        with self._lock:
            return self._run(code, timeout_s)

    def _run(self, code: str, timeout_s: float | None) -> ExecResult:
        if self._km is None:
            why = f": the kernel failed to start ({self.start_error})" if self.start_error else ""
            raise RuntimeError(f"session not started{why}")
        timeout = self.timeout_s if timeout_s is None else timeout_s
        notes: list[str] = []
        if self._own_stop is not None:
            try:
                out = self._post("/resume", {"stop_id": self._own_stop})
                self._own_stop = None
                if not out.get("resumed", False):
                    notes.append(OPERATOR_STOPPED)
            except (httpx.HTTPError, ValueError) as exc:
                notes.append(f"could not resume after the last timeout stop: {exc}")
        sig = self._library_signature()
        if sig != self._lib_sig:
            ref = self._execute(_REFRESH_LIB, STARTUP_TIMEOUT_S, silent=True)
            if ref.status == "done" and ref.error is None:
                self._lib_sig = sig
            else:  # retried before the next cell
                notes.append(f"skill library refresh failed: {ref.error or ref.status}")

        self._seq += 1
        res = self._execute(code, timeout)
        timed_out = res.status == "timeout"
        if timed_out:
            res.error = self._handle_timeout(res, timeout)
        elif res.status == "died":
            res.error = self._handle_death()
        error = "\n".join([*notes, res.error] if res.error else notes) or None
        self._log_cell(self._seq, code, timed_out, error)
        stdout = res.out.text()
        extra = list(res.notes)
        if res.images_dropped:
            extra.append(f"[{res.images_dropped} images dropped: at most {MAX_IMAGES} per cell]")
        if extra:
            stdout += ("" if not stdout or stdout.endswith("\n") else "\n") + "\n".join(extra)
        return ExecResult(stdout, error, res.images, timed_out)

    # ---- internals ------------------------------------------------------------------------

    def _launch(self) -> None:
        env = _scrub_env(dict(os.environ), self.drop_env)
        env.pop("ORAH_RUN_ID", None)
        if self.run_id:
            env["ORAH_RUN_ID"] = self.run_id
        env["ORAH_URL"] = self.daemon_url
        env["ORAH_CLIENT"] = "code"  # a Robot() built by agent code is an agent client (R45)
        # the kernel imports the same orah package as this process
        src = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH")) if p)
        km = KernelManager(kernel_name="orah", kernel_spec_manager=_SpecManager())
        self.workdir.mkdir(parents=True, exist_ok=True)
        # R34: the kernel's stdout/stderr go to our stderr (fd 2), never fd 1, which may be a
        # protocol stream (`orah mcp`); code like os.system('echo x') would corrupt it.
        km.start_kernel(env=env, cwd=str(self.workdir), stdout=2, stderr=2)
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
                res.out.add(content.get("text", ""))
            elif kind in ("execute_result", "display_data"):
                data = content.get("data", {})
                png = data.get("image/png")
                if png is not None:
                    _add_image(res, png)
                elif "text/plain" in data:
                    text = data["text/plain"]
                    res.out.add(text if text.endswith("\n") else text + "\n")
            elif kind == "error":
                tb = content.get("traceback") or []
                res.traceback = [_ANSI.sub("", t) for t in tb]
                text = "\n".join(res.traceback) if tb else (
                    f"{content.get('ename')}: {content.get('evalue')}"
                )
                res.error = _cap(text, MAX_ERROR)
            elif kind == "status" and content.get("execution_state") == "idle":
                res.status = "done"
                return

    def _handle_timeout(self, res: _Outcome, timeout: float) -> str:
        parts = [f"timed out after {timeout:g} s: the code was interrupted"]
        # stop first: halting the arm matters more than the kernel
        parts.append(self._auto_stop("the arm was stopped and holds"))
        self._km.interrupt_kernel()
        res.status = "running"
        res.error = None
        res.traceback = []
        self._collect(res, res.msg_id, time.monotonic() + INTERRUPT_GRACE_S)
        if res.status != "done":
            self.restart()
            parts.append(
                "the kernel did not respond to the interrupt and was restarted, "
                "so all variables are lost"
            )
        msg = "; ".join(parts)
        if len(res.traceback) >= 2:  # last frame before the "KeyboardInterrupt" line
            msg += "\ninterrupted at:\n" + _cap(res.traceback[-2], 2000)
        return msg

    def _handle_death(self) -> str:
        msg = "the Python kernel died and was restarted, so all variables are lost"
        # its heartbeats are gone; halt any move it left behind
        msg += "; " + self._auto_stop("the arm was stopped and holds")
        self.restart()
        return msg

    def _auto_stop(self, done: str) -> str:
        """POST /stop; remember its stop_id for resuming only if the latch was ours alone."""
        try:
            out = self._post("/stop")
        except (httpx.HTTPError, ValueError) as exc:
            return f"WARNING: could not stop the arm: {exc}"
        if out.get("already_latched", True) or not isinstance(out.get("stop_id"), int):
            by = out.get("latched_by") or "the operator"
            return f"{done}; it was already stopped by {by}, so it stays stopped"
        self._own_stop = out["stop_id"]
        return f"{done} (moves resume on the next cell)"

    def _post(self, path: str, json: dict | None = None) -> dict:
        resp = self._http.post(path, json=json)
        resp.raise_for_status()
        body = resp.json()
        return body if isinstance(body, dict) else {}

    def _log_cell(self, seq: int, code: str, timed_out: bool, error: str | None) -> None:
        payload = {"seq": seq, "code": redact(code), "timed_out": timed_out,
                   "error": redact(error) if error else error}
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


def _scrub_env(env: dict[str, str], drop: set[str]) -> dict[str, str]:
    """Remove API keys and other secrets: agent code has no business reading them."""
    names = set(drop)
    try:
        cfg = load_config()
    except (ConfigError, OSError):
        cfg = None
    if cfg is not None:
        names |= {a.key_env for a in cfg.agents.values() if a.key_env}
    return {
        k: v for k, v in env.items()
        if k not in names and not k.upper().endswith(_SECRET_SUFFIXES)
    }


def _add_image(res: _Outcome, png) -> None:
    if len(res.images) >= MAX_IMAGES:
        res.images_dropped += 1
        return
    size = len(png) * 3 // 4 if isinstance(png, str) else len(png)
    if size > MAX_PNG_BYTES:
        res.notes.append(f"[image dropped: PNG larger than {MAX_PNG_BYTES // 1_000_000} MB]")
        return
    img = _decode_png(png)
    if img is None:
        res.notes.append("[image dropped: not a decodable PNG]")
    else:
        res.images.append(img)


def _decode_png(data) -> np.ndarray | None:
    try:
        raw = base64.b64decode(data) if isinstance(data, str) else bytes(data)
    except (ValueError, TypeError):
        return None
    bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
