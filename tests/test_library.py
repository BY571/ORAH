import subprocess
import sys

import pytest

from orah.library import Library

CODE = "def pick_cube(robot):\n    return 'picked'\n"


def test_save_and_import_skill(tmp_path):
    lib = Library(tmp_path)
    entry = lib.save_skill("pick_cube", CODE, "Pick up a cube", ["pick"], "run1")
    assert entry.kind == "skill"
    assert (tmp_path / "skills" / "orah_lib" / "pick_cube.py").exists()
    out = subprocess.run(
        [sys.executable, "-c",
         (f"import sys; sys.path.insert(0, {str(tmp_path / 'skills')!r});"
          "from orah_lib import pick_cube; print(pick_cube(None))")],
        capture_output=True, text=True, check=True,
    )
    assert out.stdout.strip() == "picked"


def test_skill_must_define_named_function(tmp_path):
    lib = Library(tmp_path)
    with pytest.raises(ValueError):
        lib.save_skill("pick_cube", "def other():\n    pass\n", "d", [], None)
    with pytest.raises(ValueError):
        lib.save_skill("pick_cube", "def pick_cube(:\n", "d", [], None)
    assert not (tmp_path / "skills" / "orah_lib" / "pick_cube.py").exists()


@pytest.mark.parametrize("name", ["1bad", "has-dash", "class", "", "a b", "__init__"])
def test_invalid_name_rejected(tmp_path, name):
    lib = Library(tmp_path)
    with pytest.raises(ValueError):
        lib.save_skill(name, f"def {name}():\n    pass\n", "d", [], None)


def test_search_ranks_name_over_body(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("misc", "the gripper opens wide", [], None)
    lib.save_skill("gripper_open", "def gripper_open():\n    pass\n", "x", [], None)
    lib.save_note("tagged", "nothing", ["gripper"], None)
    names = [e.name for e in lib.search("gripper")]
    assert names == ["gripper_open", "tagged", "misc"]
    assert lib.search("zzzz") == []


def test_note_roundtrip(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("table_height", "Table is at z=0.02", ["table"], "r1")
    e = Library(tmp_path).read("table_height")
    assert e.kind == "note" and e.body == "Table is at z=0.02" and e.tags == ["table"]
    assert (tmp_path / "notes" / "table_height.md").exists()
    with pytest.raises(KeyError):
        lib.read("missing")


def test_record_use_updates_success_rate(tmp_path):
    lib = Library(tmp_path)
    lib.save_skill("a_skill", "def a_skill():\n    pass\n", "shared word", [], None)
    lib.save_skill("b_skill", "def b_skill():\n    pass\n", "shared word", [], None)
    lib.record_use("a_skill", "r1", False)
    lib.record_use("b_skill", "r1", True)
    lib.record_use("b_skill", "r2", None)
    assert lib.read("b_skill").uses == [
        {"run_id": "r1", "solved": True}, {"run_id": "r2", "solved": None}]
    assert [e.name for e in lib.search("shared")] == ["b_skill", "a_skill"]


def test_overwrite_keeps_uses(tmp_path):
    lib = Library(tmp_path)
    lib.save_skill("pick_cube", CODE, "v1", [], "r0")
    lib.record_use("pick_cube", "r1", True)
    e = lib.save_skill("pick_cube", CODE.replace("picked", "v2"), "v2", [], "r2")
    assert e.uses == [{"run_id": "r1", "solved": True}]
    assert "v2" in lib.read("pick_cube").body


def test_index_write_is_atomic_and_valid(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("n", "t", [], None)
    assert not list(tmp_path.glob("*.tmp"))
    import json
    json.loads((tmp_path / "index.json").read_text())


def test_skill_note_name_collision_rejected(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("pick_cube", "text", [], None)
    with pytest.raises(ValueError):
        lib.save_skill("pick_cube", CODE, "d", [], None)
