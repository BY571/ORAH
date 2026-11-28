import subprocess
import sys

import pytest

from orah import launcher

pytestmark = pytest.mark.launcher


def test_running_orahd_is_left_alone(monkeypatch):
    monkeypatch.setattr(launcher, "_healthy", lambda url: True)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not start orahd"))
    assert launcher.ensure_orahd("http://127.0.0.1:1", None, say=lambda s: None) is None


def test_starts_orahd_waits_for_health_and_stops_it_with_ctrl_c(monkeypatch):
    calls = {"n": 0}

    def healthy(url):  # down at first, up after the process started
        calls["n"] += 1
        return calls["n"] > 2

    monkeypatch.setattr(launcher, "_healthy", healthy)
    started = []
    real_popen = subprocess.Popen

    def popen(cmd, **kw):
        started.append(cmd)
        return real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kw)

    monkeypatch.setattr(subprocess, "Popen", popen)
    said: list[str] = []
    proc = launcher.ensure_orahd("http://127.0.0.1:1", None, say=said.append)
    assert proc is not None and proc.poll() is None
    assert started[0][1:3] == ["-m", "orah.daemon.main"]
    assert any("orahd is up" in s for s in said)
    launcher.stop_orahd(proc)
    assert proc.poll() is not None


def test_orahd_that_dies_at_start_reports_its_log(monkeypatch):
    monkeypatch.setattr(launcher, "_healthy", lambda url: False)
    real_popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: real_popen(
        [sys.executable, "-c", "print('serial port busy'); raise SystemExit(1)"], **kw))
    with pytest.raises(RuntimeError, match="serial port busy"):
        launcher.ensure_orahd("http://127.0.0.1:1", None, say=lambda s: None)
