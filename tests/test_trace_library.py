import json

import pytest

from orah.library import (
    Library,
    choose_library,
    library_counts,
    library_name,
    list_libraries,
    load_library,
    set_library_name,
)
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


def _quiet(s):
    pass


def test_a_named_library_is_archived_under_its_name_and_loads_back(tmp_path):
    root = tmp_path / "library"
    lib = Library(root)
    lib.save_skill("grab", "def grab():\n    pass\n", "grab it", [], None)
    lib.save_plan("call grab")
    set_library_name(root, "opus-grasp")
    archive = choose_library("fresh", root=root, say=_quiet)
    assert archive.name.endswith("-opus-grasp")
    Library(root).save_note("other", "a later run", [], run_id="r")  # the next run's library
    rows = list_libraries(root)
    assert [r["folder"] for r in rows] == ["current", archive.name]
    assert (rows[1]["name"], rows[1]["skills"], rows[1]["plan"]) == ("opus-grasp", 1, True)
    load_library("opus-grasp", root=root, say=_quiet)
    assert library_counts(root) == (1, 0) and Library(root).last_plan() == "call grab"
    assert archive.is_dir()  # loading copies: the archive stays
    later = [r for r in list_libraries(root) if r["notes"] == 1 and r["folder"] != "current"]
    assert len(later) == 1  # the library it replaced was archived, not lost


def test_loading_an_unknown_library_changes_nothing(tmp_path):
    root = tmp_path / "library"
    Library(root).save_skill("grab", "def grab():\n    pass\n", "grab it", [], None)
    choose_library("fresh", root=root, say=_quiet)  # an archive with another name exists
    Library(root).save_note("n", "text", [], run_id="r")
    with pytest.raises(ValueError, match="orah library list"):
        load_library("nope", root=root, say=_quiet)
    assert library_counts(root) == (0, 1)


@pytest.mark.parametrize("bad", ["", "a b", "../x", "-x"])
def test_library_names_are_checked(tmp_path, bad):
    with pytest.raises(ValueError):
        set_library_name(tmp_path, bad)
    assert library_name(tmp_path) is None


def test_library_cli_lists_and_loads(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from orah.cli import app

    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path))
    root = tmp_path / "library"
    Library(root).save_note("n", "text", [], run_id="r")
    set_library_name(root, "first")
    choose_library("fresh", root=root, say=_quiet)
    runner = CliRunner()
    out = runner.invoke(app, ["library", "list"])
    assert out.exit_code == 0 and "first" in out.output
    out = runner.invoke(app, ["library", "load", "first"])
    assert out.exit_code == 0, out.output
    assert library_counts(root) == (0, 1) and library_name(root) == "first"
    assert runner.invoke(app, ["library", "load", "nope"]).exit_code == 1


def test_trace_header_lists_each_attempt_with_its_cost(tmp_path):
    folder = tmp_path / "r1"
    _transcript(folder)
    timing = {"tokens": {"explore": {"input": 5, "output": 1}},
              "attempts": [{"inference_s": 12.5, "tokens": 180000, "solved": False},
                           {"inference_s": 9.0, "tokens": 150000, "solved": True}]}
    (folder / "meta.json").write_text(json.dumps(
        {"run_id": "r1", "task": "t", "verdict": {"solved": True, "timing": timing}}))
    md = trace_markdown(folder)
    assert "- attempt 1: 12.5 s, 180,000 tokens, solved: False" in md
    assert "- attempt 2: 9.0 s, 150,000 tokens, solved: True" in md
