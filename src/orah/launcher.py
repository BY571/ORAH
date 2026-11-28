"""Start orahd on demand, so `orah dashboard` and `orah run` are one command."""

import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from orah import paths

START_TIMEOUT_S = 30.0
STOP_TIMEOUT_S = 15.0


def _healthy(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", timeout=1.0).status_code == 200
    except httpx.HTTPError:
        return False


def ensure_orahd(url: str, config: Path | None, say=print) -> subprocess.Popen | None:
    """Return None when orahd already answers at `url`; otherwise start it, wait until it
    answers and return the process (the caller stops it with `stop_orahd`)."""
    if _healthy(url):
        return None
    log = paths.data_dir() / "logs" / "orahd.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "orah.daemon.main"]
    if config is not None:
        cmd += ["--config", str(config)]
    say(f"starting orahd (log: {log}) ...")
    out = log.open("ab")
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    out.close()
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log.read_text(errors="replace").splitlines()[-8:]
            raise RuntimeError("orahd exited while starting:\n  " + "\n  ".join(tail))
        if _healthy(url):
            say(f"orahd is up at {url}")
            return proc
        time.sleep(0.3)
    stop_orahd(proc)
    raise RuntimeError(f"orahd did not answer at {url} within {START_TIMEOUT_S:.0f} s; see {log}")


def stop_orahd(proc: subprocess.Popen | None) -> None:
    """Stop an orahd we started, the way Ctrl+C would: it stops the arm and leaves it holding."""
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(STOP_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(5)
