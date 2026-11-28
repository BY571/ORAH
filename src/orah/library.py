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
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _check_strs(**fields) -> None:
    for key, val in fields.items():
        if key == "tags":
            if not isinstance(val, list) or not all(isinstance(t, str) for t in val):
                raise ValueError("tags must be a list of strings")
        elif not isinstance(val, str):
            raise ValueError(f"{key} must be a string")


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
        try:
            return json.loads(self.index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ValueError(f"corrupt library index {self.index_path}: {e}") from e

    def _store(self, index: dict) -> None:
        _atomic_write(self.index_path, json.dumps(index, indent=2, sort_keys=True))

    def _regenerate_init(self, index: dict) -> None:
        skills = sorted(n for n, m in index.items() if m["kind"] == "skill")
        # Lazy: one broken skill must not break imports of its siblings.
        src = (
            "import importlib\n\n"
            f"__all__ = {skills!r}\n\n\n"
            "def __getattr__(name):\n"
            "    if name in __all__:\n"
            "        func = getattr(importlib.import_module(f'.{name}', __name__), name)\n"
            "        globals()[name] = func  # replace the submodule attribute\n"
            "        return func\n"
            "    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n\n\n"
            "def __dir__():\n"
            "    return sorted(__all__)\n"
        )
        _atomic_write(self.pkg / "__init__.py", src)

    def _check_free(self, index: dict, name: str, kind: str) -> None:
        if name in index and index[name]["kind"] != kind:
            raise ValueError(f"name {name!r} already used by a {index[name]['kind']}")

    # -- writes --------------------------------------------------------
    def save_skill(self, name: str, code: str, description: str,
                   tags: list[str], run_id: str | None) -> Entry:
        _check_strs(name=name, code=code, description=description, tags=tags)
        if (not name.isascii() or not name.isidentifier() or keyword.iskeyword(name)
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
        for pyc in (self.pkg / "__pycache__").glob(f"{name}.*.pyc"):
            pyc.unlink(missing_ok=True)
        created = index[name]["created_in"] if name in index else run_id
        index[name] = {"kind": "skill", "description": description, "tags": list(tags),
                       "uses": uses, "created_in": created}
        self._regenerate_init(index)
        self._store(index)
        return Entry("skill", name, description, list(tags), code, uses)

    def save_note(self, name: str, text: str, tags: list[str],
                  run_id: str | None, append: bool = False) -> Entry:
        """Write a note; with `append`, add `text` as a new paragraph to an existing one."""
        _check_strs(name=name, text=text, tags=tags)
        if not _NOTE_NAME.match(name):
            raise ValueError(f"invalid note name {name!r}")
        index = self._load()
        self._check_free(index, name, "note")
        path = self.notes / f"{name}.md"
        if append and name in index and path.exists():
            text = path.read_text(encoding="utf-8").rstrip() + "\n\n" + text
            tags = list(dict.fromkeys([*index[name]["tags"], *tags]))
        uses = index.get(name, {}).get("uses", [])
        _atomic_write(path, text)
        created = index[name]["created_in"] if name in index else run_id
        index[name] = {"kind": "note", "description": "", "tags": list(tags),
                       "uses": uses, "created_in": created}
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
                     path.read_text(encoding="utf-8"), list(meta["uses"]))

    def read(self, name: str) -> Entry:
        index = self._load()
        if name not in index:
            raise KeyError(name)
        try:
            return self._entry(name, index[name])
        except OSError as e:
            raise KeyError(f"{name}: library file missing or unreadable: {e.filename}") from e

    def search(self, query: str, k: int = 5) -> list[Entry]:
        q = _tokens(query)
        scored = []
        for name, meta in self._load().items():
            try:
                e = self._entry(name, meta)
            except OSError:
                continue
            score = (3 * len(q & _tokens(name)) + 2 * len(q & _tokens(" ".join(e.tags)))
                     + len(q & _tokens(e.description + " " + e.body)))
            if score > 0:
                scored.append((score, _success_rate(e.uses), e))
        scored.sort(key=lambda t: (-t[0], -t[1], t[2].name))
        return [e for _, _, e in scored[:k]]


def library_counts(root: Path) -> tuple[int, int]:
    """(skills, notes) in the library at `root`; (0, 0) when there is none."""
    try:
        index = json.loads((Path(root) / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, 0
    kinds = [e.get("kind") for e in index.values() if isinstance(e, dict)]
    return kinds.count("skill"), kinds.count("note")


def choose_library(mode: str, ask=None, say=print, root: Path | None = None) -> Path | None:
    """Reuse the saved library or start fresh. Fresh moves the old one to
    `library-archive/<time>` (never deletes it). `mode` "ask" asks only when there is something
    to reuse. Returns the archive path when one was made."""
    import datetime
    import shutil

    from orah import paths

    root = Path(root) if root is not None else paths.library_dir()
    skills, notes = library_counts(root)
    if not root.exists() or (skills + notes == 0 and not any(root.iterdir())):
        return None
    if mode == "ask":
        answer = (ask or (lambda q: "y"))(
            f"Library: {skills} skills, {notes} notes from earlier runs. Reuse it? "
            "(y = reuse, n = start fresh; the old one is archived)").strip().lower()
        mode = "fresh" if answer.startswith("n") else "reuse"
    if mode == "reuse":
        say(f"reusing the library: {skills} skills, {notes} notes")
        return None
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    archive = root.parent / "library-archive" / stamp
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(root), str(archive))
    say(f"starting with an empty library; the old one is in {archive}")
    return archive
