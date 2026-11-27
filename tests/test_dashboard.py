"""Dashboard (`orah dashboard`): API, gate, SSE replay, history, frames and browser safety."""

import json
import threading
import time

import pytest
from conftest import daemon_config
from fastapi.testclient import TestClient

from orah.agent.engine import Event

BASE = "http://127.0.0.1:8766"
OWN = {"Origin": BASE}


class FakeOperator:
    """Stands in for the dashboard's operator `Robot` (client "dashboard")."""

    def __init__(self, latched=False):
        self.calls = []
        self.latched = latched

    def state(self):
        return {"stop_latched": self.latched, "latched_by": "cli" if self.latched else None,
                "joints": {}}

    def stop(self):
        self.calls.append("stop")

    def resume(self):
        self.calls.append("resume")

    def close(self):
        pass


class ScriptedEngine:
    """Engine stand-in: runs `script(engine)` on the worker thread with the dashboard's gate."""

    def __init__(self, gate, on_event, judge, script):
        self.gate, self.on_event, self.judge_mode, self.script = gate, on_event, judge, script
        self.run_id = "20261127-120000-abcdef"
        self.phase = "idle"
        self.tasks = []
        self.cancelled = threading.Event()
        self.closed = False
        self.out = {}

    def emit(self, kind, data):
        if kind == "phase":
            self.phase = data["phase"]
        self.on_event(Event(time.time(), self.phase, kind, data))

    def run(self, task):
        self.tasks.append(task)
        self.script(self)

    def cancel(self):
        self.cancelled.set()

    def close(self):
        self.closed = True


def make(tmp_path, script, operator=None, cfg=None, **kw):
    from orah.dashboard.app import create_dashboard

    engines = []

    def factory(gate, on_event, judge):
        e = ScriptedEngine(gate, on_event, judge, script)
        engines.append(e)
        return e

    app = create_dashboard(cfg or daemon_config(), factory,
                           operator=operator if operator is not None else FakeOperator(),
                           runs_dir=tmp_path / "runs", port=8766, answer_wait_s=0.3, **kw)
    client = TestClient(app, base_url=BASE)
    return client, engines


def wait_idle(client, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not client.get("/api/state").json()["run"]["running"]:
            return
        time.sleep(0.02)
    raise AssertionError("the run did not finish in time")


def wait_for(cond, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached")


def read_events(client, until_kind="closed", limit=200, timeout=5.0):
    """Events of the SSE stream up to `until_kind`; fails instead of hanging."""
    box: dict = {}

    def reader():
        try:
            box["out"] = _read_events(client, until_kind, limit)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the test thread
            box["exc"] = exc

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    t.join(timeout)
    if "exc" in box:
        raise box["exc"]
    assert "out" in box, f"no {until_kind!r} event within {timeout} s"
    return box["out"]


def _read_events(client, until_kind, limit):
    out = []
    with client.stream("GET", "/api/events") as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        named = None
        for line in r.iter_lines():
            if line.startswith("event: "):
                named = line[7:]
            elif line == "":
                named = None
            elif line.startswith("data: ") and named is None:  # skip the `reset` marker
                ev = json.loads(line[6:])
                out.append(ev)
                if ev.get("kind") == until_kind or len(out) >= limit:
                    break
    return out


def test_start_run_and_stream_events(tmp_path):
    def script(e):
        e.emit("phase", {"phase": "explore"})
        e.emit("timer", {"explore_s": 0.0, "inference_s": 0.0, "running": "explore"})
        e.emit("assistant_text", {"text": "looking first"})
        e.emit("tool_result", {"name": "observe", "text": "2 images",
                               "images": ["agent_frames/transcript_0001_1_wrist.png"]})
        e.emit("phase", {"phase": "done", "solved": True, "note": "ok"})

    client, engines = make(tmp_path, script)
    r = client.post("/api/runs", json={"task": "baseline", "judge": "both"}, headers=OWN)
    assert r.status_code == 200, r.text
    assert r.json()["task"] == "place the green cube in the grey bin"
    wait_idle(client)
    assert engines[0].tasks == ["place the green cube in the grey bin"]
    assert engines[0].judge_mode == "both"
    assert engines[0].closed  # per-run resources released after the run

    # a client connecting after the fact gets the whole run replayed, in order
    evs = read_events(client)
    kinds = [e["kind"] for e in evs]
    assert kinds[0] == "run"
    assert evs[0]["data"] == {"task": "place the green cube in the grey bin", "judge": "both"}
    assert kinds[1:] == ["phase", "timer", "assistant_text", "tool_result", "phase", "closed"]
    tr = evs[4]
    assert tr["run_id"] == "20261127-120000-abcdef"
    assert tr["data"]["images"] == ["agent_frames/transcript_0001_1_wrist.png"]
    assert evs[3]["data"]["text"] == "looking first"
    assert [e["seq"] for e in evs] == sorted(e["seq"] for e in evs)


def test_second_run_conflicts(tmp_path):
    def script(e):
        e.emit("phase", {"phase": "awaiting_acceptance"})
        e.out["answer"] = e.gate.wait_acceptance("plan")

    client, engines = make(tmp_path, script)
    assert client.post("/api/runs", json={"task": "a"}, headers=OWN).status_code == 200
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    r = client.post("/api/runs", json={"task": "b"}, headers=OWN)
    assert r.status_code == 409
    assert len(engines) == 1
    client.post("/api/end", headers=OWN)
    wait_idle(client)
    # after the run, a new one may start
    assert client.post("/api/runs", json={"task": "c"}, headers=OWN).status_code == 200
    client.post("/api/end", headers=OWN)
    wait_idle(client)


def test_run_refused_while_arm_is_stopped(tmp_path):
    client, engines = make(tmp_path, lambda e: None, operator=FakeOperator(latched=True))
    r = client.post("/api/runs", json={"task": "a"}, headers=OWN)
    assert r.status_code == 409
    assert "Resume" in r.json()["detail"]
    assert engines == []


def test_accept_unblocks_gate(tmp_path):
    def script(e):
        e.emit("phase", {"phase": "awaiting_acceptance"})
        e.out["answer"] = e.gate.wait_acceptance("grab, lift, drop")

    client, engines = make(tmp_path, script)
    # nothing is waiting yet: refused instead of being stored for later
    assert client.post("/api/accept", headers=OWN).status_code == 409
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    assert client.get("/api/state").json()["waiting"] == "acceptance"
    assert client.post("/api/accept", headers=OWN).status_code == 200
    wait_idle(client)
    assert engines[0].out["answer"] == ("accept", None)
    # a verdict is not an acceptance: the gate kind must match
    assert client.post("/api/verdict", json={"solved": True}, headers=OWN).status_code == 409


def test_reject_note_reaches_engine(tmp_path):
    def script(e):
        e.out["answers"] = [e.gate.wait_acceptance("p1"), e.gate.wait_acceptance("p2")]

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    assert client.post("/api/reject", json={"note": "move the bin left first"},
                       headers=OWN).status_code == 200
    wait_for(lambda: engines[0].gate.waiting == "acceptance")
    client.post("/api/reject", json={"note": "   "}, headers=OWN)
    wait_idle(client)
    assert engines[0].out["answers"] == [("reject", "move the bin left first"),
                                         ("reject", "rejected by the operator")]


def test_human_verdict_via_api(tmp_path):
    def script(e):
        e.emit("phase", {"phase": "judging"})
        e.out["v"] = e.gate.judge("task", 1)

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "judge")
    r = client.post("/api/verdict", json={"solved": False, "note": "cube on the rim"},
                    headers=OWN)
    assert r.status_code == 200
    wait_idle(client)
    assert engines[0].out["v"] == {"solved": False, "note": "cube on the rim", "judge": "human"}


def test_end_releases_every_wait_and_cancels(tmp_path):
    def script(e):
        e.out["a"] = e.gate.wait_acceptance("p")
        e.out["o"] = e.gate.wait_operator("explore step limit reached")
        e.out["j"] = e.gate.judge("t", 1)

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    t0 = time.monotonic()
    assert client.post("/api/end", headers=OWN).status_code == 200
    wait_idle(client)
    assert time.monotonic() - t0 < 2.0
    e = engines[0]
    assert e.cancelled.is_set()
    assert e.out["a"] == ("end", None)
    assert e.out["o"] == "end"
    assert e.out["j"]["solved"] is None
    kinds = [ev["kind"] for ev in read_events(client)]
    assert "ending" in kinds and kinds[-1] == "closed"


def test_stop_and_resume_proxy_as_operator(live_daemon, tmp_path):
    import httpx

    url, _app = live_daemon
    cfg = daemon_config()
    cfg.daemon.port = int(url.rsplit(":", 1)[1])

    def script(e):
        e.emit("phase", {"phase": "paused", "reason": "the arm was stopped"})
        e.out["o"] = e.gate.wait_operator("the arm was stopped")

    from orah.dashboard.app import create_dashboard

    engines = []

    def factory(gate, on_event, judge):
        engines.append(ScriptedEngine(gate, on_event, judge, script))
        return engines[-1]

    # no operator injected: the dashboard talks to orahd itself as client "dashboard"
    app = create_dashboard(cfg, factory, runs_dir=tmp_path / "runs", port=8766)
    client = TestClient(app, base_url=BASE)

    def daemon_state():
        return httpx.get(url + "/state").json()

    assert client.post("/api/stop", headers=OWN).status_code == 200
    st = daemon_state()
    assert st["stop_latched"] is True and st["latched_by"] == "dashboard"
    assert client.get("/api/state").json()["arm"]["stop_latched"] is True
    # a resume as an agent client would be refused (R31); as "dashboard" it clears the latch
    assert client.post("/api/resume", headers=OWN).status_code == 200
    assert daemon_state()["stop_latched"] is False

    # a run paused on the operator continues when Resume is pressed
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "operator")
    r = client.post("/api/resume", headers=OWN)
    assert r.json()["continued"] is True
    wait_idle(client)
    assert engines[0].out["o"] == "continue"


def _write_run(runs, run_id, task, started, timing=None, solved=None):
    d = runs / run_id
    d.mkdir(parents=True)
    meta = {"run_id": run_id, "task": task, "agent": "a", "started": started}
    if timing is not None:
        meta["verdict"] = {"solved": solved, "note": "", "judge": "human", "timing": timing}
    (d / "meta.json").write_text(json.dumps(meta))


def test_history_reads_timing_from_run_folders(tmp_path):
    runs = tmp_path / "runs"
    base = "place the green cube in the grey bin"
    _write_run(runs, "r2", base, "2026-11-27T12:00:00",
               {"explore_s": 30.5, "first_request_s": 20.0,
                "attempts": [{"inference_s": 9.0, "solved": False},
                             {"inference_s": 7.5, "solved": True}]}, solved=True)
    _write_run(runs, "r1", base, "2026-11-26T09:00:00",
               {"explore_s": 80.0, "first_request_s": None, "attempts": []}, solved=False)
    _write_run(runs, "r3", "wave hello", "2026-11-27T13:00:00",
               {"explore_s": 1.0, "first_request_s": None, "attempts": []}, solved=False)
    _write_run(runs, "r4", base, "2026-11-27T14:00:00")  # still open or not an engine run
    (runs / "broken").mkdir()
    (runs / "broken" / "meta.json").write_text("{not json")

    client, _ = make(tmp_path, lambda e: None)
    rows = client.get("/api/history", params={"task": "baseline"}).json()["runs"]
    assert [r["run_id"] for r in rows] == ["r1", "r2"]  # oldest first, for the trend
    r2 = rows[1]
    assert r2 == {"run_id": "r2", "task": base, "agent": "a", "start": "2026-11-27T12:00:00",
                  "explore_s": 30.5, "first_request_s": 20.0,
                  "attempts": [{"inference_s": 9.0, "solved": False},
                               {"inference_s": 7.5, "solved": True}],
                  "solved": True}
    assert rows[0]["solved"] is False and rows[0]["attempts"] == []
    every = client.get("/api/history").json()
    assert {r["run_id"] for r in every["runs"]} == {"r1", "r2", "r3"}
    assert every["tasks"] == [base, "wave hello"]


def test_frames_path_traversal_refused(tmp_path):
    runs = tmp_path / "runs"
    frames = runs / "run1" / "agent_frames"
    frames.mkdir(parents=True)
    (frames / "a.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (tmp_path / "secret.png").write_bytes(b"secret")
    (runs / "run1" / "meta.json").write_text("{}")
    (frames / "link.png").symlink_to(tmp_path / "secret.png")

    client, _ = make(tmp_path, lambda e: None)
    ok = client.get("/frames/run1/agent_frames/a.png")
    assert ok.status_code == 200 and ok.content.startswith(b"\x89PNG")
    for path in ("/frames/run1/..%2F..%2Fsecret.png",
                 "/frames/run1/agent_frames/..%2F..%2F..%2Fsecret.png",
                 "/frames/..%2F/secret.png",
                 "/frames/%2E%2E/secret.png",
                 "/frames/run1/agent_frames/link.png",  # symlink out of the run folder
                 "/frames/run1/meta.json",  # images only
                 "/frames/run1/agent_frames/missing.png"):
        r = client.get(path)
        assert r.status_code == 404, path
        assert b"secret" not in r.content


def test_foreign_origin_refused(tmp_path):
    op = FakeOperator()
    client, _ = make(tmp_path, lambda e: None, operator=op)
    for origin in ("http://evil.example", "null", "http://127.0.0.1:9999",
                   "http://localhost:8765"):
        r = client.post("/api/stop", headers={"Origin": origin})
        assert r.status_code == 403, origin
    assert op.calls == []
    assert client.post("/api/runs", json={"task": "a"},
                       headers={"Origin": "http://evil.example"}).status_code == 403
    # its own origin (either loopback spelling) and origin-less local tools are fine
    assert client.post("/api/stop", headers=OWN).status_code == 200
    assert client.post("/api/stop",
                       headers={"Origin": "http://localhost:8766"}).status_code == 200
    assert client.post("/api/stop").status_code == 200
    assert op.calls == ["stop"] * 3
    # DNS rebinding: a foreign Host is refused while bound to loopback
    evil = TestClient(client.app, base_url="http://evil.example:8766")
    assert evil.get("/").status_code == 403
    assert evil.post("/api/stop").status_code == 403
    assert op.calls == ["stop"] * 3


def test_page_and_static_assets_served(tmp_path):
    client, _ = make(tmp_path, lambda e: None)
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "/static/app.js" in page.text and "Baseline" in page.text
    for name in ("app.js", "style.css"):
        assert client.get(f"/static/{name}").status_code == 200


@pytest.mark.parametrize("body", [{"task": "  "}, {"task": "a", "judge": "robot"}])
def test_bad_run_request_is_400(tmp_path, body):
    client, engines = make(tmp_path, lambda e: None)
    assert client.post("/api/runs", json=body, headers=OWN).status_code == 400
    assert engines == []


def test_engine_failure_is_reported_as_event(tmp_path):
    def script(e):
        raise RuntimeError("kernel died")

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_idle(client)
    evs = read_events(client)
    errs = [e["data"]["message"] for e in evs if e["kind"] == "error"]
    assert errs and "RuntimeError: kernel died" in errs[0]
    assert engines[0].closed
