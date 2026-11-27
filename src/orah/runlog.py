"""Per-run logging for the daemon: events, state, frames, verdicts."""

import json
import secrets
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class RunLogger:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self._lock = threading.RLock()
        self._active: str | None = None
        self._seq: dict[str, int] = {}

    def _dir(self, run_id: str | None) -> Path:
        d = self.runs_dir / (run_id if run_id else "session")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _append(self, path: Path, obj: dict) -> None:
        line = json.dumps(obj, default=str) + "\n"
        with self._lock, open(path, "a", encoding="utf-8") as f:
            f.write(line)

    def _write_json(self, path: Path, obj: dict) -> None:
        with self._lock:
            path.write_text(json.dumps(obj, indent=2, default=str))

    def start_run(self, task: str, agent: str, client: str) -> str:
        with self._lock:
            now = datetime.now()
            run_id = f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"
            run = self.runs_dir / run_id
            (run / "frames").mkdir(parents=True)
            (run / "code").mkdir()
            self._write_json(
                run / "meta.json",
                {"run_id": run_id, "task": task, "agent": agent, "client": client,
                 "started": now.isoformat()},
            )
            self._active = run_id
            return run_id

    def end_run(self, run_id: str, verdict: dict | None = None) -> None:
        with self._lock:
            meta_path = self.runs_dir / run_id / "meta.json"
            meta = json.loads(meta_path.read_text())
            meta["ended"] = datetime.now().isoformat()
            if verdict is not None:
                meta["verdict"] = verdict
                self.set_verdict(run_id, verdict)
            self._write_json(meta_path, meta)
            if self._active == run_id:
                self._active = None

    def active_run(self) -> str | None:
        return self._active

    def set_verdict(self, run_id: str, verdict: dict) -> None:
        self._write_json(self._dir(run_id) / "verdict.json", verdict)

    def log_event(self, kind: str, payload: dict, run_id: str | None = None) -> None:
        ev = {"t": datetime.now().isoformat(), "kind": kind, "payload": payload}
        if run_id is None:
            path = self._dir(None) / f"{datetime.now():%Y-%m-%d}.jsonl"
        else:
            path = self._dir(run_id) / "events.jsonl"
        self._append(path, ev)

    def log_state(self, joints: dict, run_id: str | None) -> None:
        if run_id is None:
            return
        self._append(
            self._dir(run_id) / "state.jsonl",
            {"t": datetime.now().isoformat(), "joints": joints},
        )

    def log_frame(self, camera: str, image: np.ndarray, run_id: str | None) -> str:
        """Save an RGB image as JPEG; returns path relative to the run folder."""
        with self._lock:
            key = run_id or "session"
            seq = self._seq.get(key, 0)
            self._seq[key] = seq + 1
            rel = f"frames/{seq:06d}_{camera}.jpg"
            path = self._dir(run_id) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if not ok:
                raise ValueError("JPEG encoding failed")
            path.write_bytes(buf.tobytes())
        if run_id is not None:
            self.log_event("frame", {"camera": camera, "path": rel}, run_id)
        return rel
