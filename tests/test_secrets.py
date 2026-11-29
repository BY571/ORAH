import subprocess
from pathlib import Path

import numpy as np
from conftest import ScriptedModel, say

from orah.agent.loop import AgentLoop
from orah.secrets import redact
from orah.tools import Tool, ToolResult

KEY = "sk-ant-fake-key1"  # too short to look like a real key to the scan below


def test_redact_replaces_secret_values_by_their_name():
    env = {"ANTHROPIC_API_KEY": KEY, "GH_TOKEN": "ghp_1234567890", "HOME": "/home/x", "PIN_KEY": "123"}
    text = f"key {KEY} token ghp_1234567890 home /home/x pin 123"
    assert redact(text, env) == ("key [redacted ANTHROPIC_API_KEY] token [redacted GH_TOKEN] "
                                 "home /home/x pin 123")


def test_a_key_the_agent_reads_from_a_file_never_reaches_model_transcript_or_page(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    leak = Tool("run_python", "run code", {"type": "object", "properties": {}},
                lambda args: ToolResult(f"ANTHROPIC_API_KEY={KEY}\n", [("wrist", np.zeros((4, 4, 3), np.uint8))]))
    events = []
    model = ScriptedModel([say("", ("run_python", {})), say("", ("finish", {}))])
    loop = AgentLoop(model, [leak], tmp_path / "t.jsonl", on_event=lambda k, d: events.append(d))
    loop.add_user_message("go")
    loop.step_until({"finish"})
    assert KEY not in repr(model.calls[-1][0])
    assert KEY not in (tmp_path / "t.jsonl").read_text()
    assert KEY not in repr(events)
    assert "[redacted ANTHROPIC_API_KEY]" in (tmp_path / "t.jsonl").read_text()


def test_mcp_results_are_redacted(monkeypatch):
    from orah.mcp_server import to_content

    monkeypatch.setenv("OPENAI_API_KEY", "sk-proj-0123456789abcdef")
    out = to_content(ToolResult("found sk-proj-0123456789abcdef"))
    assert out[0].text == "found [redacted OPENAI_API_KEY]"


def test_no_api_key_is_committed():
    """Every tracked file, and every new one `git add .` would pick up, scanned for the
    shapes of Anthropic, OpenAI and GitHub keys."""
    import re

    root = Path(__file__).resolve().parents[1]
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                           cwd=root, capture_output=True, text=True,
                           check=True).stdout.split()
    shape = re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}|sk-(?:proj-)?[A-Za-z0-9]{32,}|gh[pousr]_[A-Za-z0-9]{30,}")
    hits = []
    for name in files:
        path = root / name
        if path.name == ".env" or not path.is_file():
            hits += [name] if path.name == ".env" else []
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        hits += [f"{name}: {m.group()[:12]}..." for m in shape.finditer(text)]
    assert hits == []
