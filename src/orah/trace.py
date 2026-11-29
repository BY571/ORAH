"""A run's reasoning trace as readable Markdown, built from the transcripts the loop writes.

Every run folder keeps `transcript*.jsonl` (one per explore segment or inference attempt), with
the model's reasoning, words, tool calls and tool results. `trace_markdown` renders them in
order; nothing extra is stored while the run happens.
"""

import json
from pathlib import Path

FENCE = "```"


def _block(text: str, lang: str = "") -> str:
    fence = FENCE if FENCE not in text else "~~~~"
    return f"{fence}{lang}\n{text.rstrip()}\n{fence}"


def transcripts(folder: Path) -> list[Path]:
    """Exploration first (one file across all its segments, so it is written last), then the
    attempts in order."""
    def key(p: Path) -> tuple:
        n = p.stem.rsplit("-", 1)[-1]
        return (p.name != "transcript.jsonl", int(n) if n.isdigit() else 0, p.name)
    return sorted(Path(folder).glob("transcript*.jsonl"), key=key)


def trace_markdown(folder: Path) -> str:
    folder = Path(folder)
    meta = {}
    if (folder / "meta.json").exists():
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    out = [f"# Trace {meta.get('run_id', folder.name)}", "",
           f"- task: {meta.get('task', '?')}", f"- agent: {meta.get('agent', '?')}",
           f"- started: {meta.get('started', '?')}", f"- ended: {meta.get('ended', '-')}"]
    verdict = meta.get("verdict") or {}
    if verdict:
        out.append(f"- solved: {verdict.get('solved')}" + (f" ({verdict['note']})" if verdict.get("note") else ""))
    tokens = (verdict.get("timing") or {}).get("tokens")
    if tokens:
        out.append(f"- tokens: {json.dumps(tokens)}")
    for i, a in enumerate((verdict.get("timing") or {}).get("attempts") or [], 1):
        cost = f", {a['tokens']:,} tokens" if isinstance(a.get("tokens"), int) else ""
        out.append(f"- attempt {i}: {a.get('inference_s')} s{cost}, solved: {a.get('solved')}")
    for path in transcripts(folder):
        out += ["", f"## {path.stem}", ""]
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            m = json.loads(line)
            role, text = m.get("role"), (m.get("text") or "").strip()
            if role == "system":
                out += ["<details><summary>system prompt</summary>", "", _block(text), "", "</details>", ""]
            elif role == "user":
                out += ["### prompt", "", text, ""]
            elif role == "assistant":
                if m.get("reasoning"):
                    out += ["### agent thinks", ""] + [f"> {r}" if r else ">" for r in m["reasoning"].strip().splitlines()] + [""]
                if text:
                    out += ["### agent says", "", text, ""]
                for call in m.get("tool_calls") or []:
                    args = dict(call.get("args") or {})
                    code = args.pop("code", None)
                    out += [f"### calls `{call.get('name')}`", ""]
                    if args:
                        out += [_block(json.dumps(args, indent=2), "json"), ""]
                    if code:
                        out += [_block(code, "python"), ""]
            elif role == "tool":
                out += ["#### result", "", _block(text or "(empty)"), ""]
                for img in m.get("images") or []:
                    out.append(f"- image: {img.get('label', '')} `{img.get('path', '')}`")
                if m.get("images"):
                    out.append("")
    return "\n".join(out).rstrip() + "\n"
