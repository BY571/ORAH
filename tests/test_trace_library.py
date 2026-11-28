import json

from orah.library import Library, choose_library, library_counts
from orah.trace import trace_markdown


def _transcript(folder):
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"run_id": folder.name, "task": "pick the cube"}))
    rows = [
        {"role": "system", "text": "you control an arm"},
        {"role": "user", "text": "Task: pick the cube"},
        {"role": "assistant", "text": "Looking first.", "reasoning": "The cube is green.\nFind it.",
         "tool_calls": [{"name": "run_python", "args": {"code": "print(1)"}}]},
        {"role": "tool", "text": "1", "images": [{"label": "overview", "path": "agent_frames/a.png"}]},
    ]
    (folder / "transcript.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def test_trace_has_prompts_reasoning_calls_and_results(tmp_path):
    _transcript(tmp_path / "r1")
    md = trace_markdown(tmp_path / "r1")
    order = ["you control an arm", "Task: pick the cube", "> The cube is green.", "> Find it.",
             "Looking first.", "print(1)", "#### result", "agent_frames/a.png"]
    positions = [md.index(s) for s in order]
    assert positions == sorted(positions)


def test_trace_puts_exploration_before_the_attempts(tmp_path):
    import os

    from orah.trace import transcripts

    folder = tmp_path / "r1"
    folder.mkdir()
    for i, name in enumerate(["transcript-attempt-10.jsonl", "transcript-attempt-2.jsonl",
                              "transcript.jsonl"]):
        (folder / name).write_text("")
        os.utime(folder / name, (1000 + i, 1000 + i))  # exploration written last, as in a run
    assert [p.name for p in transcripts(folder)] == [
        "transcript.jsonl", "transcript-attempt-2.jsonl", "transcript-attempt-10.jsonl"]


def test_fresh_archives_the_library_and_reuse_keeps_it(tmp_path):
    root = tmp_path / "library"
    Library(root).save_note("n1", "text", [], run_id="r")
    assert library_counts(root) == (0, 1)
    assert choose_library("reuse", root=root, say=lambda s: None) is None
    assert library_counts(root) == (0, 1)
    archive = choose_library("ask", ask=lambda q: "n", root=root, say=lambda s: None)
    assert archive is not None and library_counts(archive) == (0, 1)
    assert not root.exists()  # the next run starts with an empty library


def test_nothing_to_ask_without_a_library(tmp_path):
    asked = []
    choose_library("ask", ask=asked.append, root=tmp_path / "library", say=lambda s: None)
    assert asked == []
