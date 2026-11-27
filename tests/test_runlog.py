import json
import re
import threading

import numpy as np
import pytest

from orah.runlog import RunLogger


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_start_and_end_run_creates_layout(tmp_path):
    log = RunLogger(tmp_path)
    rid = log.start_run("pick cube", "claude", "cli")
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", rid)
    run = tmp_path / rid
    meta = json.loads((run / "meta.json").read_text())
    assert (meta["task"], meta["agent"], meta["client"]) == ("pick cube", "claude", "cli")
    assert (run / "frames").is_dir() and (run / "code").is_dir()
    assert log.active_run() == rid
    log.end_run(rid, {"success": True})
    assert log.active_run() is None
    meta = json.loads((run / "meta.json").read_text())
    assert "ended" in meta and meta["verdict"] == {"success": True}
    log.set_verdict(rid, {"score": 1})
    assert json.loads((run / "verdict.json").read_text()) == {"score": 1}


def test_second_end_cannot_overwrite_the_verdict(tmp_path):
    from orah.runlog import RunAlreadyEnded

    log = RunLogger(tmp_path)
    rid = log.start_run("t", "a", "cli")
    log.end_run(rid, {"solved": True, "note": "human"})
    with pytest.raises(RunAlreadyEnded, match=rid):
        log.end_run(rid, {"solved": None, "note": "orahd shut down"})
    meta = json.loads((tmp_path / rid / "meta.json").read_text())
    assert meta["verdict"] == {"solved": True, "note": "human"}
    assert json.loads((tmp_path / rid / "verdict.json").read_text())["note"] == "human"


def test_event_without_run_goes_to_session_log(tmp_path):
    log = RunLogger(tmp_path)
    log.log_event("ping", {"a": 1})
    files = list((tmp_path / "session").glob("*.jsonl"))
    assert len(files) == 1
    ev = lines(files[0])[0]
    assert ev["kind"] == "ping" and ev["payload"] == {"a": 1} and "t" in ev
    rid = log.start_run("t", "a", "c")
    log.log_event("cmd", {"x": 2}, rid)
    assert lines(tmp_path / rid / "events.jsonl")[0]["kind"] == "cmd"
    log.log_state({"j1": 0.5}, rid)
    assert lines(tmp_path / rid / "state.jsonl")[0]["joints"] == {"j1": 0.5}


def test_frames_written_as_jpeg_and_referenced_in_events(tmp_path):
    log = RunLogger(tmp_path)
    rid = log.start_run("t", "a", "c")
    img = np.zeros((16, 16, 3), np.uint8)
    img[..., 0] = 255  # red in RGB
    rel = log.log_frame("wrist", img, rid)
    rel2 = log.log_frame("wrist", img, rid)
    assert rel != rel2 and rel.endswith("_wrist.jpg") and rel.startswith("frames/")
    data = (tmp_path / rid / rel).read_bytes()
    assert data[:2] == b"\xff\xd8"
    import cv2

    dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert dec[8, 8, 2] > 200 and dec[8, 8, 0] < 50  # BGR: red channel high
    ev = lines(tmp_path / rid / "events.jsonl")
    assert ev[0]["kind"] == "frame" and ev[0]["payload"]["path"] == rel
    assert log.log_frame("top", img, None).endswith("_top.jpg")


def test_two_runs_have_distinct_ids(tmp_path):
    log = RunLogger(tmp_path)
    assert len({log.start_run("t", "a", "c") for _ in range(20)}) == 20


def test_concurrent_log_event_lines_intact(tmp_path):
    log = RunLogger(tmp_path)
    rid = log.start_run("t", "a", "c")
    big = "x" * 20000

    def work(i):
        for j in range(50):
            log.log_event("e", {"i": i, "j": j, "pad": big}, rid)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    evs = lines(tmp_path / rid / "events.jsonl")
    assert len(evs) == 400


def test_concurrent_events_each_exactly_once(tmp_path):
    log = RunLogger(tmp_path)
    rid = log.start_run("t", "a", "c")

    def work(i):
        for j in range(100):
            log.log_event("e", {"i": i, "j": j, "pad": "y" * 5000}, rid)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    seen = [(e["payload"]["i"], e["payload"]["j"]) for e in lines(tmp_path / rid / "events.jsonl")]
    assert sorted(seen) == [(i, j) for i in range(8) for j in range(100)]


def test_concurrent_frames_unique_files(tmp_path):
    log = RunLogger(tmp_path)
    rid = log.start_run("t", "a", "c")
    img = np.zeros((8, 8, 3), np.uint8)
    out, mu = [], threading.Lock()

    def work():
        for _ in range(30):
            r = log.log_frame("cam", img, rid)
            with mu:
                out.append(r)

    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(set(out)) == 240
    assert len(list((tmp_path / rid / "frames").glob("*.jpg"))) == 240


def test_session_frames_logged_and_not_overwritten_across_instances(tmp_path):
    img = np.zeros((8, 8, 3), np.uint8)
    a = RunLogger(tmp_path).log_frame("cam", img, None)
    b = RunLogger(tmp_path).log_frame("cam", img, None)
    assert a != b and a.startswith("session/frames/")
    assert (tmp_path / a).exists() and (tmp_path / b).exists()
    evs = [e for f in (tmp_path / "session").glob("*.jsonl") for e in lines(f)]
    assert [e["payload"]["path"] for e in evs if e["kind"] == "frame"] == [a, b]


def test_run_frames_not_overwritten_across_instances(tmp_path):
    img = np.zeros((8, 8, 3), np.uint8)
    rid = RunLogger(tmp_path).start_run("t", "a", "c")
    a = RunLogger(tmp_path).log_frame("cam", img, rid)
    b = RunLogger(tmp_path).log_frame("cam", img, rid)
    assert a != b


def test_state_without_run_goes_to_session(tmp_path):
    log = RunLogger(tmp_path)
    log.log_state({"j": 1.0}, None)
    files = list((tmp_path / "session").glob("state-*.jsonl"))
    assert len(files) == 1 and lines(files[0])[0]["joints"] == {"j": 1.0}


def test_bad_run_ids_rejected(tmp_path):

    log = RunLogger(tmp_path)
    img = np.zeros((8, 8, 3), np.uint8)
    for bad in ["../evil", "20240101-000000-abcdef", "x/y", ""]:
        # "" is falsy-but-not-None: must not silently go to session
        for call in (
            lambda bad=bad: log.log_event("k", {}, bad),
            lambda bad=bad: log.log_state({}, bad),
            lambda bad=bad: log.log_frame("c", img, bad),
            lambda bad=bad: log.set_verdict(bad, {}),
            lambda bad=bad: log.end_run(bad),
        ):
            with pytest.raises(ValueError):
                call()
    assert not (tmp_path.parent / "evil").exists()
    assert not (tmp_path / "20240101-000000-abcdef").exists()
