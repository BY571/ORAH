"""Keep API keys out of everything the agent produces.

The code session removes keys from its environment, but agent code runs as you and could
still read a key from a file (a `.env`, a shell profile). `redact` replaces the value of every
secret looking environment variable of this process with `[redacted NAME]`, and the agent
loop applies it to each tool result before the model, the transcript or the dashboard see it.
"""

import os
from collections.abc import Mapping

SECRET_SUFFIXES = ("_API_KEY", "_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIALS")
MIN_SECRET_CHARS = 8  # shorter values would redact ordinary words


def secret_values(environ: Mapping[str, str] | None = None,
                  names: set[str] | frozenset[str] = frozenset()) -> dict[str, str]:
    """{value: name} of the variables named in `names` or ending in a secret suffix."""
    environ = os.environ if environ is None else environ
    out = {}
    for name, value in environ.items():
        if (name in names or name.upper().endswith(SECRET_SUFFIXES)) and len(value) >= MIN_SECRET_CHARS:
            out[value] = name
    return out


def redact(text: str, environ: Mapping[str, str] | None = None,
           names: set[str] | frozenset[str] = frozenset()) -> str:
    if not text:
        return text
    for value, name in sorted(secret_values(environ, names).items(), key=lambda kv: -len(kv[0])):
        if value in text:
            text = text.replace(value, f"[redacted {name}]")
    return text
