"""Per-run logging for the daemon: events, state, frames, verdicts."""

import json
import os
import re
import secrets
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

_RUN_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")



class RunAlreadyEnded(Exception):
    """end_run on a run that has already ended: the first verdict is kept."""

class RunLogger:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self._lock = threading.RLock()
        self._active: str | None = None
        self._seq: dict[str, int] = {}

    def _dir(self, run_id: str | None) -> Path:
        """Run folder for a valid, existing run id; the session folder for None."""
        if run_id is None:
            d = self.runs_dir / "session"
            d.mkdir(parents=True, exist_ok=True)
            return d
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            raise ValueError(f"invalid run id: {run_id!r}")
        d = self.runs_dir / run_id
        if not d.is_dir():
            raise ValueError(f"unknown run id: {run_id}")
        return d

    def _append(self, path: Path, obj: dict) -> None:
        line = json.dumps(obj, default=str) + "\n"
        with self._lock, open(path, "a", encoding="utf-8") as f:
            f.write(line)

    def _write_json(self, path: Path, obj: dict) -> None:
        """Atomic replace so readers never see a half-written file."""
        with self._lock:
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(obj, indent=2, default=str))
            os.replace(tmp, path)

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
            meta_path = self._dir(run_id) / "meta.json"
            meta = json.loads(meta_path.read_text())
            if "ended" in meta:  # a second end must not overwrite the verdict
                raise RunAlreadyEnded(f"run {run_id} already ended at {meta['ended']}")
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
        d = self._dir(run_id)
        name = "state.jsonl" if run_id else f"state-{datetime.now():%Y-%m-%d}.jsonl"
        self._append(d / name, {"t": datetime.now().isoformat(), "joints": joints})

    def log_frame(self, camera: str, image: np.ndarray, run_id: str | None) -> str:
        """Save an RGB image as JPEG and log a "frame" event.

        Returns the path relative to the run folder (`frames/<seq>_<camera>.jpg`),
        or, when run_id is None, relative to runs_dir (`session/frames/...`).
        The same path is stored in the frame event.
        """
        d = self._dir(run_id)
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("JPEG encoding failed")
        frames = d / "frames"
        with self._lock:
            frames.mkdir(exist_ok=True)
            key = str(d)
            if key not in self._seq:  # seed from disk so restarts never overwrite
                self._seq[key] = 1 + max(
                    (int(f.name.split("_", 1)[0]) for f in frames.glob("[0-9]*_*.jpg")),
                    default=-1,
                )
            seq = self._seq[key]
            self._seq[key] = seq + 1
            name = f"{seq:06d}_{camera}.jpg"
            (frames / name).write_bytes(buf.tobytes())
        rel = f"frames/{name}" if run_id else f"session/frames/{name}"
        self.log_event("frame", {"camera": camera, "path": rel}, run_id)
        return rel
