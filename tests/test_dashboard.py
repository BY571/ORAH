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
        self.state_calls = 0
        self.block_state = None  # a threading.Event: state() waits on it when set
        self.run_id = None
        self.ended = []

    def state(self):
        self.state_calls += 1
        if self.block_state is not None:
            self.block_state.wait(10)
        return {"stop_latched": self.latched, "latched_by": "cli" if self.latched else None,
                "joints": {"shoulder_pan": float(self.state_calls)}, "moving": False}

    def end_run(self, verdict):
        self.ended.append((self.run_id, verdict))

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

    def run(self, task, mode="explore"):
        self.tasks.append(task)
        self.mode = mode
        self.script(self)

    # the engine's order: the opening event first, then the gate wait
    def ask(self, plan):
        self.emit("inference_requested", {"plan": plan})
        self.emit("phase", {"phase": "awaiting_acceptance"})
        return self.gate.wait_acceptance(plan)

    def judging(self, n=1):
        self.emit("phase", {"phase": "judging"})
        return self.gate.judge("task", n)

    def pause(self, reason):
        self.emit("phase", {"phase": "paused", "reason": reason})
        return self.gate.wait_operator(reason)

    def cancel(self, halt=None):
        self.cancelled.set()
        if halt is not None:
            halt()

    def close(self):
        self.closed = True


def make(tmp_path, script, operator=None, cfg=None, **kw):
    from orah.dashboard.app import create_dashboard

    engines = []

    def factory(gate, on_event, judge, agent=None):
        e = ScriptedEngine(gate, on_event, judge, script)
        e.agent = agent
        engines.append(e)
        return e

    app = create_dashboard(cfg or daemon_config(), factory,
                           operator=operator if operator is not None else FakeOperator(),
                           runs_dir=tmp_path / "runs", port=8766, **kw)
    client = TestClient(app, base_url=BASE)
    return client, engines


def wait_idle(client, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not client.get("/api/state").json()["run"]["running"]:
            return
        time.sleep(0.02)
    raise AssertionError("the run did not finish in time")


def opened(client, kind):
    """seq of the event that opened the current wait of `kind` (what the page posts)."""
    return client.get("/api/state").json()["open"][kind]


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
    assert r.json()["task"] == "pick up the green cube"
    wait_idle(client)
    assert engines[0].tasks == ["pick up the green cube"]
    assert engines[0].judge_mode == "both"
    assert engines[0].closed  # per-run resources released after the run

    # a client connecting after the fact gets the whole run replayed, in order
    evs = read_events(client)
    kinds = [e["kind"] for e in evs]
    assert kinds[0] == "run"
    assert evs[0]["data"] == {"task": "pick up the green cube", "judge": "both", "agent": None,
                                 "mode": "explore"}
    assert kinds[1:] == ["phase", "timer", "assistant_text", "tool_result", "phase", "closed"]
    tr = evs[4]
    assert tr["run_id"] == "20261127-120000-abcdef"
    assert tr["data"]["images"] == ["agent_frames/transcript_0001_1_wrist.png"]
    assert evs[3]["data"]["text"] == "looking first"
    assert [e["seq"] for e in evs] == sorted(e["seq"] for e in evs)


def test_second_run_conflicts(tmp_path):
    def script(e):
        e.out["answer"] = e.ask("plan")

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
        e.out["answer"] = e.ask("grab, lift, drop")

    client, engines = make(tmp_path, script)
    # nothing is waiting yet: refused instead of being stored for later
    assert client.post("/api/accept", json={"seq": 1}, headers=OWN).status_code == 409
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    assert client.get("/api/state").json()["waiting"] == "acceptance"
    seq = opened(client, "acceptance")
    # a verdict is not an acceptance: the gate kind must match
    assert client.post("/api/verdict", json={"seq": seq, "solved": True},
                       headers=OWN).status_code == 409
    assert client.post("/api/accept", json={"seq": seq}, headers=OWN).status_code == 200
    wait_idle(client)
    assert engines[0].out["answer"] == ("accept", None)
    # a second click on the same request is stale
    r = client.post("/api/accept", json={"seq": seq}, headers=OWN)
    assert r.status_code == 409 and "stale" in r.json()["detail"]


def test_reject_note_reaches_engine(tmp_path):
    def script(e):
        e.out["answers"] = [e.ask("p1"), e.ask("p2")]

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    first = opened(client, "acceptance")
    assert client.post("/api/reject", json={"seq": first, "note": "move the bin left first"},
                       headers=OWN).status_code == 200
    wait_for(lambda: opened(client, "acceptance") not in (None, first))
    client.post("/api/reject", json={"seq": opened(client, "acceptance"), "note": "   "},
                headers=OWN)
    wait_idle(client)
    assert engines[0].out["answers"] == [("reject", "move the bin left first"),
                                         ("reject", "rejected by the operator")]


def test_human_verdict_via_api(tmp_path):
    def script(e):
        e.out["v"] = e.judging(1)

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "judge")
    r = client.post("/api/verdict", json={"seq": opened(client, "judge"), "solved": False,
                                          "note": "cube on the rim"}, headers=OWN)
    assert r.status_code == 200
    wait_idle(client)
    assert engines[0].out["v"] == {"solved": False, "note": "cube on the rim", "judge": "human"}


def test_end_releases_every_wait_and_cancels(tmp_path):
    def script(e):
        e.out["a"] = e.ask("p")
        e.out["o"] = e.pause("explore step limit reached")
        e.out["j"] = e.judging(1)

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
        e.out["o"] = e.pause("the arm was stopped during run_python (by dashboard)")

    from orah.dashboard.app import create_dashboard

    engines = []

    def factory(gate, on_event, judge, agent=None):
        engines.append(ScriptedEngine(gate, on_event, judge, script))
        return engines[-1]

    # no operator injected: the dashboard talks to orahd itself as client "dashboard"
    app = create_dashboard(cfg, factory, runs_dir=tmp_path / "runs", port=8766,
                           arm_poll_s=0.05)

    def daemon_state():
        return httpx.get(url + "/state").json()

    with TestClient(app, base_url=BASE) as client:
        assert client.post("/api/stop", headers=OWN).status_code == 200
        st = daemon_state()
        assert st["stop_latched"] is True and st["latched_by"] == "dashboard"
        wait_for(lambda: (client.get("/api/state").json()["arm"] or {}).get("stop_latched"))
        # a resume as an agent client would be refused (R31); as "dashboard" it clears it
        assert client.post("/api/resume", headers=OWN).status_code == 200
        assert daemon_state()["stop_latched"] is False

        # an arm-stop pause: Continue is refused while the arm is stopped, Resume continues
        client.post("/api/runs", json={"task": "a"}, headers=OWN)
        wait_for(lambda: engines and engines[0].gate.waiting == "operator")
        client.post("/api/stop", headers=OWN)
        seq = opened(client, "operator")
        r = client.post("/api/continue", json={"seq": seq}, headers=OWN)
        assert r.status_code == 409 and "press Resume first" in r.json()["detail"]
        assert engines[0].gate.waiting == "operator"
        r = client.post("/api/resume", headers=OWN)
        assert r.json()["continued"] is True
        wait_idle(client)
        assert engines[0].out["o"] == "continue"
        assert daemon_state()["stop_latched"] is False


def _write_run(runs, run_id, task, started, timing=None, solved=None):
    d = runs / run_id
    d.mkdir(parents=True)
    meta = {"run_id": run_id, "task": task, "agent": "a", "started": started}
    if timing is not None:
        meta["verdict"] = {"solved": solved, "note": "", "judge": "human", "timing": timing}
    (d / "meta.json").write_text(json.dumps(meta))


def test_history_reads_timing_from_run_folders(tmp_path):
    runs = tmp_path / "runs"
    base = "pick up the green cube"
    _write_run(runs, "r2", base, "2026-11-27T12:00:00",
               {"explore_s": 30.5, "first_request_s": 20.0,
                "attempts": [{"inference_s": 9.0, "solved": False},
                             {"inference_s": 7.5, "solved": True}],
                "tokens": {"explore": {"input": 1000, "output": 200},
                           "inference": {"input": 500, "output": 50}}}, solved=True)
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
                  "tokens": 1750, "solved": True}
    assert rows[0]["solved"] is False and rows[0]["attempts"] == []
    assert rows[0]["tokens"] is None  # recorded before token tracking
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


# ---- review fix round 1 ------------------------------------------------------------------


def test_stale_answer_does_not_reach_a_newer_wait(tmp_path):
    """R39: an answer carries the seq of the event that opened its wait."""
    def script(e):
        e.out["answers"] = [e.ask("p1"), e.ask("p2")]

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "acceptance")
    old = opened(client, "acceptance")
    assert client.post("/api/reject", json={"seq": old, "note": "n"},
                       headers=OWN).status_code == 200
    wait_for(lambda: opened(client, "acceptance") not in (None, old)
             and engines[0].gate.waiting == "acceptance")
    # a late or repeated click from the first request (e.g. a second tab) must not accept p2
    r = client.post("/api/accept", json={"seq": old}, headers=OWN)
    assert r.status_code == 409 and "stale" in r.json()["detail"]
    assert client.post("/api/accept", json={}, headers=OWN).status_code == 409  # no seq
    time.sleep(0.1)
    assert engines[0].gate.waiting == "acceptance"
    assert len(engines[0].out.get("answers", [])) == 0
    client.post("/api/end", headers=OWN)
    wait_idle(client)
    assert engines[0].out["answers"] == [("reject", "n"), ("end", None)]


def test_step_limit_pause_needs_continue_not_resume(tmp_path):
    """R40: Resume only resumes the arm; a step-limit pause waits for Continue."""
    from orah.agent.engine import STEP_LIMIT_REASON

    def script(e):
        e.out["o"] = e.pause(STEP_LIMIT_REASON)

    op = FakeOperator()
    client, engines = make(tmp_path, script, operator=op)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "operator")
    r = client.post("/api/resume", headers=OWN)
    assert r.status_code == 200 and r.json()["continued"] is False
    assert op.calls == ["resume"]
    time.sleep(0.1)
    assert engines[0].gate.waiting == "operator"
    seq = opened(client, "operator")
    assert client.post("/api/continue", json={"seq": seq}, headers=OWN).status_code == 200
    wait_idle(client)
    assert engines[0].out["o"] == "continue"
    assert op.calls == ["resume"]  # Continue never touches the arm


def test_continue_refused_while_arm_stopped(tmp_path):
    def script(e):
        e.out["o"] = e.pause("the arm was stopped during run_python (by cli)")

    op = FakeOperator()
    client, engines = make(tmp_path, script, operator=op)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].gate.waiting == "operator")
    op.latched = True
    seq = opened(client, "operator")
    r = client.post("/api/continue", json={"seq": seq}, headers=OWN)
    assert r.status_code == 409
    assert r.json()["detail"] == "the arm is stopped, press Resume first"
    assert engines[0].gate.waiting == "operator"
    client.post("/api/end", headers=OWN)
    wait_idle(client)
    assert engines[0].out["o"] == "end"


def test_arm_state_is_polled_once_and_pushed(tmp_path):
    op = FakeOperator()
    client, _ = make(tmp_path, lambda e: None, operator=op, arm_poll_s=0.05)
    with client:
        wait_for(lambda: client.get("/api/state").json()["arm"] is not None)
        calls = op.state_calls
        for _ in range(20):  # /api/state serves the cached value
            client.get("/api/state")
        assert op.state_calls - calls < 5  # only the background poller calls orahd
        op.latched = True
        box = {}

        def reader():
            with client.stream("GET", "/api/events") as r:
                named = None
                for line in r.iter_lines():
                    if line.startswith("event: "):
                        named = line[7:]
                    elif line.startswith("data: ") and named == "arm":
                        arm = json.loads(line[6:])
                        if arm.get("stop_latched"):
                            box["arm"] = arm
                            return

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        t.join(3)
        assert box.get("arm", {}).get("latched_by") == "cli"
        assert "joints" not in box["arm"]  # only the fields the page shows


def test_stop_does_not_queue_behind_blocked_requests(tmp_path):
    op = FakeOperator()
    client, _ = make(tmp_path, lambda e: None, operator=op, arm_poll_s=60)
    with client:
        op.block_state = threading.Event()
        workers = [threading.Thread(target=lambda: client.post(
            "/api/runs", json={"task": "a"}, headers=OWN), daemon=True) for _ in range(45)]
        for w in workers:
            w.start()
        time.sleep(0.5)  # the worker thread pool is now full of requests blocked on orahd
        box = {}

        def stopper():
            box["r"] = client.post("/api/stop", headers=OWN)

        t = threading.Thread(target=stopper, daemon=True)
        t0 = time.monotonic()
        t.start()
        t.join(3)
        took = time.monotonic() - t0
        op.block_state.set()
        for w in workers:
            w.join(10)
        assert "r" in box and box["r"].status_code == 200, f"stop took {took:.1f} s"
        assert op.calls[0] == "stop"
        wait_idle(client)


def test_server_exit_with_open_stream_ends_hung_run(tmp_path):
    """An open SSE tab must not block exit; a run whose engine never returns gets its arm
    stopped, its kernel closed and is ended in orahd as the operator."""
    import socket

    import httpx

    from orah.dashboard.app import create_dashboard, make_server

    hang = threading.Event()

    def script(e):
        e.emit("phase", {"phase": "explore"})
        hang.wait(30)  # a model call that never returns; ignores cancel

    engines = []

    def factory(gate, on_event, judge, agent=None):
        engines.append(ScriptedEngine(gate, on_event, judge, script))
        return engines[-1]

    op = FakeOperator()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_dashboard(daemon_config(), factory, operator=op, runs_dir=tmp_path / "runs",
                           port=port, end_join_s=0.5)
    server = make_server(app, "127.0.0.1", port, log_level="error")
    srv = threading.Thread(target=server.run, daemon=True)
    srv.start()
    wait_for(lambda: server.started, 10)
    base = f"http://127.0.0.1:{port}"
    try:
        assert httpx.post(base + "/api/runs", json={"task": "a"}).status_code == 200
        wait_for(lambda: engines and engines[0].phase == "explore")
        streamed = threading.Event()

        def tab():
            with httpx.stream("GET", base + "/api/events", timeout=None) as r:
                for _ in r.iter_lines():
                    streamed.set()

        reader = threading.Thread(target=tab, daemon=True)
        reader.start()
        assert streamed.wait(3)
        server.handle_exit(2, None)  # SIGINT
        srv.join(8)
        assert not srv.is_alive(), "server did not exit with an SSE tab open"
        e = engines[0]
        assert e.cancelled.is_set()
        assert op.calls and set(op.calls) == {"stop"}
        assert e.closed
        assert op.ended == [(e.run_id, {"solved": None, "note": "interrupted: dashboard exit"})]
    finally:
        hang.set()
        server.should_exit = True


def test_end_stops_the_arm_before_the_engine_winds_down(tmp_path):
    release = threading.Event()

    def script(e):
        e.emit("phase", {"phase": "explore"})
        release.wait(10)  # a model call in flight: the engine sees cancel only after it

    op = FakeOperator()
    client, engines = make(tmp_path, script, operator=op)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_for(lambda: engines and engines[0].phase == "explore")
    assert client.post("/api/end", headers=OWN).status_code == 200
    try:
        assert op.calls == ["stop"]  # stopped now, by the operator client
        assert client.get("/api/state").json()["run"]["running"] is True
    finally:
        release.set()
    wait_idle(client)


def test_server_exit_stops_the_arm_without_waiting_for_the_engine(tmp_path):
    import socket

    from orah.dashboard.app import create_dashboard, make_server

    hang = threading.Event()

    def script(e):
        e.emit("phase", {"phase": "explore"})
        hang.wait(30)

    engines = []

    def factory(gate, on_event, judge, agent=None):
        engines.append(ScriptedEngine(gate, on_event, judge, script))
        return engines[-1]

    op = FakeOperator()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_dashboard(daemon_config(), factory, operator=op, runs_dir=tmp_path / "runs",
                           port=port, end_join_s=5.0)
    server = make_server(app, "127.0.0.1", port, log_level="error")
    srv = threading.Thread(target=server.run, daemon=True)
    srv.start()
    wait_for(lambda: server.started, 10)
    try:
        import httpx

        assert httpx.post(f"http://127.0.0.1:{port}/api/runs",
                          json={"task": "a"}).status_code == 200
        wait_for(lambda: engines and engines[0].phase == "explore")
        server.handle_exit(2, None)  # first SIGINT
        wait_for(lambda: "stop" in op.calls, 1.0)  # well before end_join_s
    finally:
        hang.set()
        server.should_exit = True
        srv.join(8)


def test_event_log_is_bounded_with_marker(tmp_path):
    def script(e):
        for i in range(30):
            e.emit("assistant_text", {"text": f"t{i}"})

    client, _ = make(tmp_path, script, max_events=10)
    client.post("/api/runs", json={"task": "a"}, headers=OWN)
    wait_idle(client)
    evs = read_events(client)
    assert evs[0]["kind"] == "truncated"
    assert evs[0]["data"]["dropped"] == 32 - 10  # run + 30 texts + closed, 10 kept
    assert len(evs) == 11 and evs[-1]["kind"] == "closed"
    assert [e["seq"] for e in evs[1:]] == list(range(evs[1]["seq"], evs[1]["seq"] + 10))


def test_history_tolerates_bad_attempts(tmp_path):
    runs = tmp_path / "runs"
    _write_run(runs, "r1", "x", "2026-11-27T12:00:00",
               {"explore_s": 1.0, "first_request_s": None, "attempts": 5})
    _write_run(runs, "r2", "x", "2026-11-27T13:00:00",
               {"explore_s": "fast", "attempts": [1, {"inference_s": True, "solved": True}]})
    client, _ = make(tmp_path, lambda e: None)
    rows = client.get("/api/history", params={"task": "x"}).json()["runs"]
    assert [r["attempts"] for r in rows] == [[], [{"inference_s": None, "solved": True}]]
    assert rows[1]["explore_s"] is None


def test_csp_header(tmp_path):
    client, _ = make(tmp_path, lambda e: None)
    csp = client.get("/").headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert "unsafe-inline" not in csp


def test_cli_factory_closes_what_it_built_when_construction_fails(tmp_path, monkeypatch):
    import yaml
    from typer.testing import CliRunner

    import orah.dashboard.app as dash
    import orah.models
    import orah.sdk
    import orah.session
    from orah.cli import app as cli

    log = []

    class Client:
        def __init__(self, url, *a, client=None, **k):
            self.name = type(self).__name__

        def close(self):
            log.append(f"close {self.name}")

    class Robot(Client):
        pass

    class Cameras(Client):
        pass

    class Session:
        def __init__(self, *a, **k):
            pass

        def start(self):
            log.append("start session")

        def shutdown(self):
            log.append("shutdown session")

    class BrokenEngine:
        def __init__(self, *a, **k):
            raise RuntimeError("engine would not build")

    import orah.agent.engine

    captured = {}
    monkeypatch.setattr(orah.agent.engine, "RunEngine", BrokenEngine)
    monkeypatch.setattr(orah.models, "make_model", lambda *a, **k: object())
    monkeypatch.setattr(orah.sdk, "Robot", Robot)
    monkeypatch.setattr(orah.sdk, "Cameras", Cameras)
    monkeypatch.setattr(orah.session, "CodeSession", Session)
    monkeypatch.setattr(dash, "create_dashboard",
                        lambda cfg, factory, **k: captured.setdefault("factory", factory))
    monkeypatch.setattr(dash, "serve_dashboard", lambda *a, **k: None)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(daemon_config().model_dump(mode="json")))
    res = CliRunner().invoke(cli, ["dashboard", "--config", str(cfg_path)])
    assert res.exit_code == 0, res.output
    with pytest.raises(RuntimeError, match="engine would not build"):
        captured["factory"](object(), lambda ev: None, "human")
    assert log == ["start session", "shutdown session", "close Cameras", "close Robot"]


# ---- review fix round 2 ------------------------------------------------------------------


def test_verdict_posted_while_critic_runs_is_held_for_that_wait(tmp_path):
    """R41: with judge "both" the human wait opens only after the critic; a click on the
    panel (drawn at `phase: judging`) is held for that wait, not refused."""
    critic_done = threading.Event()

    def script(e):
        e.emit("phase", {"phase": "judging"})
        time.sleep(0.6)  # the critic's model call
        critic_done.set()
        e.out["v"] = e.gate.judge("task", 1)

    client, engines = make(tmp_path, script)
    client.post("/api/runs", json={"task": "a", "judge": "both"}, headers=OWN)
    wait_for(lambda: opened(client, "judge") is not None)
    t0 = time.monotonic()
    r = client.post("/api/verdict", json={"seq": opened(client, "judge"), "solved": True,
                                          "note": "in the bin"}, headers=OWN)
    assert r.status_code == 200, r.text
    assert time.monotonic() - t0 < 0.3  # held, not waited for: no worker blocks
    assert not critic_done.is_set()
    # a second click on the held answer is stale
    r = client.post("/api/verdict", json={"seq": opened(client, "judge") or -1,
                                          "solved": False}, headers=OWN)
    assert r.status_code == 409
    wait_idle(client)
    assert engines[0].out["v"] == {"solved": True, "note": "in the bin", "judge": "human"}


def test_held_answer_is_dropped_by_a_newer_wait_or_end():
    from orah.dashboard.app import DashboardGate

    g = DashboardGate()
    g.open("acceptance", 5)
    assert g.answer("acceptance", ("accept", None), 5) is None  # held
    g.open("acceptance", 9)  # a newer request replaces the one that was answered
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("a", g.wait_acceptance("p")),
                         daemon=True)
    t.start()
    t.join(0.3)
    assert t.is_alive(), "the held answer for seq 5 reached the wait opened by seq 9"
    g.end()
    t.join(2)
    assert box["a"] == ("end", None)

    g = DashboardGate()
    g.open("judge", 3)
    assert g.answer("judge", {"solved": True}, 3) is None
    g.end()
    assert g.judge("t", 1)["solved"] is None  # end() discards it


def test_stop_survives_shut_down_pool_for_refresh(tmp_path):
    op = FakeOperator()
    client, _ = make(tmp_path, lambda e: None, operator=op)
    desk = client.app.state.desk

    def stop():
        op.calls.append("stop")
        desk.stop_pool.shutdown(wait=False)  # server exiting between stop and refresh

    op.stop = stop
    r = client.post("/api/stop", headers=OWN)
    assert r.status_code == 200 and op.calls == ["stop"]


def test_arm_poller_never_delays_exit(tmp_path):
    """A poll stuck in orahd's /state (10 s timeout) must not hold interpreter exit."""
    import subprocess
    import sys
    from pathlib import Path

    code = f"""
import sys, threading, time
sys.path[:0] = [{str(Path(__file__).parent)!r}]
from conftest import daemon_config
from fastapi.testclient import TestClient
from orah.dashboard.app import create_dashboard

entered = threading.Event()
class Op:
    def state(self):
        entered.set()
        time.sleep(8)
        return {{}}
app = create_dashboard(daemon_config(), lambda *a: None, operator=Op(),
                       runs_dir={str(tmp_path)!r}, arm_poll_s=0.05)
with TestClient(app, base_url="http://127.0.0.1:8766"):
    entered.wait(5)
print("left", flush=True)
"""
    t0 = time.monotonic()
    res = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True,
                         text=True, timeout=30)
    took = time.monotonic() - t0
    assert "left" in res.stdout, res.stderr
    assert took < 6, f"exit took {took:.1f} s"


def test_app_js_knows_the_pause_reasons_the_engine_uses():
    from pathlib import Path

    from orah.agent.engine import STEP_LIMIT_REASON
    from orah.agent.loop import MODEL_ERROR

    js = (Path(__file__).parents[1] / "src/orah/dashboard/static/app.js").read_text()
    assert f'const STEP_LIMIT_REASON = "{STEP_LIMIT_REASON}";' in js
    assert f'const MODEL_ERROR = "{MODEL_ERROR}";' in js


def test_relax_then_move_home_from_the_dashboard(live_daemon, tmp_path):
    import httpx

    url, _app = live_daemon
    cfg = daemon_config()
    cfg.daemon.port = int(url.rsplit(":", 1)[1])
    from orah.dashboard.app import create_dashboard

    app = create_dashboard(cfg, lambda *a: pytest.fail("no run"), runs_dir=tmp_path / "runs",
                           port=8766, arm_poll_s=0.05)
    with TestClient(app, base_url=BASE) as client:
        client.post("/api/stop", headers=OWN)
        assert client.post("/api/relax", headers=OWN).status_code == 200
        st = httpx.get(url + "/state").json()
        assert st["torque"] is False and st["stop_latched"] is True
        r = client.post("/api/home", headers=OWN)
        assert r.status_code == 200, r.text
        st = httpx.get(url + "/state").json()
        assert st["torque"] is True and st["stop_latched"] is False


def test_move_home_is_refused_during_a_run(tmp_path):
    from orah.dashboard.app import create_dashboard

    def script(e):
        e.out["o"] = e.pause("waiting")

    engines = []

    def factory(gate, on_event, judge, agent=None):
        engines.append(ScriptedEngine(gate, on_event, judge, script))
        return engines[-1]

    app = create_dashboard(daemon_config(), factory, operator=FakeOperator(),
                           runs_dir=tmp_path / "runs", port=8766)
    with TestClient(app, base_url=BASE) as client:
        client.post("/api/runs", json={"task": "a"}, headers=OWN)
        wait_for(lambda: engines and engines[0].gate.waiting == "operator")
        r = client.post("/api/home", headers=OWN)
        assert r.status_code == 409 and "end the run" in r.json()["detail"]


def test_info_names_the_agent_and_model(tmp_path):
    from orah.dashboard.app import create_dashboard

    cfg = daemon_config()
    name = cfg.default_agent
    app = create_dashboard(cfg, lambda *a: None, operator=FakeOperator(),
                           runs_dir=tmp_path / "runs", port=8766, agent=name)
    with TestClient(app, base_url=BASE) as client:
        info = client.get("/api/info").json()
    assert info["agent"] == name and info["model"] == cfg.agents[name].model
    assert info["kind"] == cfg.agents[name].kind


def test_trace_download_and_library_count(tmp_path):
    from orah.dashboard.app import create_dashboard
    from orah.library import Library

    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "transcript.jsonl").write_text(json.dumps(
        {"role": "assistant", "text": "", "reasoning": "think hard"}))
    Library(tmp_path / "lib").save_note("n1", "x", [], run_id="r1")
    app = create_dashboard(daemon_config(), lambda *a: None, operator=FakeOperator(),
                           runs_dir=runs, port=8766, library_dir=tmp_path / "lib")
    with TestClient(app, base_url=BASE) as client:
        r = client.get("/api/trace/r1")
        assert r.status_code == 200 and "> think hard" in r.text
        assert "r1-trace.md" in r.headers["content-disposition"]
        assert client.get("/api/trace/nope").status_code == 404
        assert client.get("/api/trace/..%2Fx").status_code == 404
        assert client.get("/api/library").json() == {"skills": 0, "notes": 1}


def test_live_deltas_go_to_the_side_channel_not_the_event_log(tmp_path):
    from orah.agent.engine import Event
    from orah.dashboard.app import _Desk

    desk = _Desk(lambda *a: None, FakeOperator(), 100, 1.0)
    desk.on_event(Event(0.0, "explore", "live_delta", {"kind": "reasoning", "text": "abc"}))
    desk.on_event(Event(0.0, "explore", "live_delta", {"kind": "reasoning", "text": "def"}))
    assert desk.live == {"kind": "reasoning", "text": "abcdef"} and not desk.events
    desk.on_event(Event(0.0, "explore", "thinking", {"text": "abcdef"}))
    assert desk.live is None and [e["kind"] for e in desk.events] == ["thinking"]


def test_say_queues_a_message_for_the_running_engine(tmp_path):
    from orah.dashboard.app import create_dashboard

    def script(e):
        e.out["o"] = e.pause("waiting")

    engines = []

    def factory(gate, on_event, judge, agent=None):
        eng = ScriptedEngine(gate, on_event, judge, script)
        eng.said = []
        eng.say = eng.said.append
        engines.append(eng)
        return eng

    app = create_dashboard(daemon_config(), factory, operator=FakeOperator(),
                           runs_dir=tmp_path / "runs", port=8766)
    with TestClient(app, base_url=BASE) as client:
        assert client.post("/api/say", json={"text": "hi"}, headers=OWN).status_code == 409
        client.post("/api/runs", json={"task": "a"}, headers=OWN)
        wait_for(lambda: engines and engines[0].gate.waiting == "operator")
        assert client.post("/api/say", json={"text": "  "}, headers=OWN).status_code == 400
        assert client.post("/api/say", json={"text": "use the wrist camera"}, headers=OWN).status_code == 200
        assert engines[0].said == ["use the wrist camera"]


# ---- the model picker ------------------------------------------------------------------

def test_agents_lists_the_config_and_built_in_models_with_their_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("K", "secret")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client, _ = make(tmp_path, lambda e: None)
    d = client.get("/api/agents").json()
    rows = {r["name"]: r for r in d["agents"]}
    assert d["default"] == "a" and {"a", "claude", "gpt"} <= set(rows)
    assert rows["a"]["ready"] and not rows["claude"]["ready"]
    assert rows["claude"]["key_env"] == "ANTHROPIC_API_KEY"


def test_the_picked_agent_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk")
    client, engines = make(tmp_path, lambda e: None)
    r = client.post("/api/runs", json={"task": "baseline", "agent": "claude"}, headers=OWN)
    assert r.status_code == 200 and r.json()["agent"] == "claude"
    wait_idle(client)
    assert engines[0].agent == "claude"


@pytest.mark.parametrize("agent, word", [("nope", "unknown agent"), ("gpt", "OPENAI_API_KEY")])
def test_an_unknown_agent_or_one_without_its_key_is_refused(tmp_path, monkeypatch, agent, word):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client, engines = make(tmp_path, lambda e: None)
    r = client.post("/api/runs", json={"task": "baseline", "agent": agent}, headers=OWN)
    assert r.status_code == 400 and word in r.json()["detail"]
    assert engines == []


# ---- the mode picker -----------------------------------------------------------------------

def test_an_inference_run_starts_in_inference_mode(tmp_path, monkeypatch):
    from orah.library import Library

    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))
    Library(tmp_path / "data" / "library").save_note("n", "facts", [], run_id="r")
    client, engines = make(tmp_path, lambda e: None)
    r = client.post("/api/runs", json={"task": "baseline", "mode": "inference"}, headers=OWN)
    assert r.status_code == 200 and r.json()["mode"] == "inference"
    wait_idle(client)
    assert engines[0].mode == "inference"


@pytest.mark.parametrize("mode, word", [("dream", "mode must be"), ("inference", "library")])
def test_a_bad_mode_or_inference_on_an_empty_library_is_refused(tmp_path, monkeypatch, mode, word):
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path / "data"))  # no library there
    client, engines = make(tmp_path, lambda e: None)
    r = client.post("/api/runs", json={"task": "baseline", "mode": mode}, headers=OWN)
    assert r.status_code == 400 and word in r.json()["detail"]
    assert engines == []
