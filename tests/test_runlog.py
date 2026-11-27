import json
import re
import threading

import numpy as np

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
