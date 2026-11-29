"""API keys from a `.env` file, so they need not be exported in every terminal.

Read from `.env` in the current folder, then `.env` next to the config file
(~/.config/orah/.env). A variable already in the environment is never overwritten, and an
empty value in the file sets nothing.
"""

import os
from collections.abc import MutableMapping
from pathlib import Path

from orah import paths


def env_files() -> list[Path]:
    return [Path.cwd() / ".env", paths.config_path().parent / ".env"]


def parse(text: str) -> dict[str, str]:
    """KEY=value lines; blank lines, # comments, `export ` and matching quotes are allowed."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key.isidentifier() and value:
            out[key] = value
    return out


def load_env(files: list[Path] | None = None,
             environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Set the variables from the files that are not set yet; returns the names set."""
    environ = os.environ if environ is None else environ
    loaded: list[str] = []
    for path in env_files() if files is None else files:
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for key, value in parse(text).items():
            if not environ.get(key):
                environ[key] = value
                loaded.append(key)
    return loaded
