"""Skill and note library: functions and facts the agent saves for later runs."""

from __future__ import annotations

import ast
import json
import keyword
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_NOTE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_-]*$")


@dataclass
class Entry:
    kind: Literal["skill", "note"]
    name: str
    description: str
    tags: list[str]
    body: str
    uses: list[dict] = field(default_factory=list)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _success_rate(uses: list[dict]) -> float:
    judged = [u for u in uses if u.get("solved") is not None]
    return sum(bool(u["solved"]) for u in judged) / len(judged) if judged else 0.0


class Library:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.pkg = self.root / "skills" / "orah_lib"
        self.notes = self.root / "notes"
        self.index_path = self.root / "index.json"

    # -- index ---------------------------------------------------------
    def _load(self) -> dict:
        if not self.index_path.exists():
            return {}
        return json.loads(self.index_path.read_text())

    def _store(self, index: dict) -> None:
        _atomic_write(self.index_path, json.dumps(index, indent=2, sort_keys=True))

    def _regenerate_init(self, index: dict) -> None:
        skills = sorted(n for n, m in index.items() if m["kind"] == "skill")
        lines = [f"from .{n} import {n}" for n in skills]
        lines.append(f"__all__ = {skills!r}")
        _atomic_write(self.pkg / "__init__.py", "\n".join(lines) + "\n")

    def _check_free(self, index: dict, name: str, kind: str) -> None:
        if name in index and index[name]["kind"] != kind:
            raise ValueError(f"name {name!r} already used by a {index[name]['kind']}")

    # -- writes --------------------------------------------------------
    def save_skill(self, name: str, code: str, description: str,
                   tags: list[str], run_id: str | None) -> Entry:
        if (not name.isidentifier() or keyword.iskeyword(name)
                or name.startswith("__")):
            raise ValueError(f"invalid skill name {name!r}: must be a Python identifier")
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise ValueError(f"skill code has a syntax error: {e}") from e
        if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
                   for n in tree.body):
            raise ValueError(f"skill code must define a function named {name!r}")
        index = self._load()
        self._check_free(index, name, "skill")
        uses = index.get(name, {}).get("uses", [])
        _atomic_write(self.pkg / f"{name}.py", code)
        index[name] = {"kind": "skill", "description": description, "tags": list(tags),
                       "uses": uses, "created_in": run_id}
        self._regenerate_init(index)
        self._store(index)
        return Entry("skill", name, description, list(tags), code, uses)

    def save_note(self, name: str, text: str, tags: list[str],
                  run_id: str | None) -> Entry:
        if not _NOTE_NAME.match(name):
            raise ValueError(f"invalid note name {name!r}")
        index = self._load()
        self._check_free(index, name, "note")
        uses = index.get(name, {}).get("uses", [])
        _atomic_write(self.notes / f"{name}.md", text)
        index[name] = {"kind": "note", "description": "", "tags": list(tags),
                       "uses": uses, "created_in": run_id}
        self._store(index)
        return Entry("note", name, "", list(tags), text, uses)

    def record_use(self, name: str, run_id: str, solved: bool | None) -> None:
        index = self._load()
        if name not in index:
            raise KeyError(name)
        index[name]["uses"].append({"run_id": run_id, "solved": solved})
        self._store(index)

    # -- reads ---------------------------------------------------------
    def _entry(self, name: str, meta: dict) -> Entry:
        path = (self.pkg / f"{name}.py") if meta["kind"] == "skill" else (self.notes / f"{name}.md")
        return Entry(meta["kind"], name, meta["description"], list(meta["tags"]),
                     path.read_text(), list(meta["uses"]))

    def read(self, name: str) -> Entry:
        index = self._load()
        if name not in index:
            raise KeyError(name)
        return self._entry(name, index[name])

    def search(self, query: str, k: int = 5) -> list[Entry]:
        q = _tokens(query)
        scored = []
        for name, meta in self._load().items():
            e = self._entry(name, meta)
            score = (3 * len(q & _tokens(name)) + 2 * len(q & _tokens(" ".join(e.tags)))
                     + len(q & _tokens(e.description + " " + e.body)))
            if score > 0:
                scored.append((score, _success_rate(e.uses), e))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2].name))
        return [e for _, _, e in scored[:k]]
