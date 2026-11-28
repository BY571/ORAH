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


def test_note_append_adds_a_paragraph_and_merges_tags(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("gripper", "jaws at the bottom", ["gripper"], "r1")
    e = lib.save_note("gripper", "moving jaw is on the left", ["camera"], "r1", append=True)
    assert e.body == "jaws at the bottom\n\nmoving jaw is on the left"
    assert Library(tmp_path).read("gripper").tags == ["gripper", "camera"]
    assert lib.save_note("fresh", "first", [], "r1", append=True).body == "first"  # new note
    assert lib.save_note("gripper", "replaced", [], "r1").body == "replaced"


def test_skill_note_name_collision_rejected(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("pick_cube", "text", [], None)
    with pytest.raises(ValueError):
        lib.save_skill("pick_cube", CODE, "d", [], None)


def _import_in_subprocess(tmp_path, stmt):
    return subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, {str(tmp_path / 'skills')!r}); {stmt}"],
        check=False, capture_output=True, text=True)


def test_broken_skill_does_not_break_sibling(tmp_path):
    lib = Library(tmp_path)
    lib.save_skill("bad_one", "import nonexistent_mod\ndef bad_one():\n    pass\n", "d", [], None)
    lib.save_skill("pick_cube", CODE, "d", [], None)
    out = _import_in_subprocess(tmp_path, "from orah_lib import pick_cube; print(pick_cube(1))")
    assert out.returncode == 0 and out.stdout.strip() == "picked"
    bad = _import_in_subprocess(tmp_path, "import orah_lib; print(dir(orah_lib)); orah_lib.bad_one")
    assert bad.returncode != 0 and "nonexistent_mod" in bad.stderr
    miss = _import_in_subprocess(tmp_path, "import orah_lib; orah_lib.nope")
    assert "AttributeError" in miss.stderr


@pytest.mark.parametrize("kwargs", [
    {"tags": "abc"}, {"tags": [1]}, {"description": None}, {"code": 5}, {"code": None},
])
def test_skill_input_types_validated(tmp_path, kwargs):
    args = {"name": "pick_cube", "code": CODE, "description": "d", "tags": [], "run_id": None}
    args.update(kwargs)
    with pytest.raises(ValueError):
        Library(tmp_path).save_skill(**args)


def test_note_input_types_validated(tmp_path):
    lib = Library(tmp_path)
    with pytest.raises(ValueError):
        lib.save_note("n", None, [], None)
    with pytest.raises(ValueError):
        lib.save_note("n", "t", "tag", None)
    with pytest.raises(ValueError):
        lib.save_note(3, "t", [], None)


def test_missing_file_and_corrupt_index(tmp_path):
    lib = Library(tmp_path)
    lib.save_note("gone", "findme", [], None)
    lib.save_note("here", "findme", [], None)
    (tmp_path / "notes" / "gone.md").unlink()
    assert [e.name for e in lib.search("findme")] == ["here"]
    with pytest.raises(KeyError, match="gone.md"):
        lib.read("gone")
    (tmp_path / "index.json").write_text("{not json")
    with pytest.raises(ValueError, match="index.json"):
        lib.search("x")
    assert (tmp_path / "index.json").read_text() == "{not json"


def test_non_ascii_name_rejected_and_utf8(tmp_path):
    lib = Library(tmp_path)
    with pytest.raises(ValueError):
        lib.save_skill("pïck", "def pïck():\n    pass\n", "d", [], None)
    lib.save_note("u", "Grösse ✓", ["ü"], None)
    assert lib.read("u").body == "Grösse ✓"


def test_overwrite_removes_stale_pyc_and_keeps_created_in(tmp_path):
    import json
    lib = Library(tmp_path)
    lib.save_skill("pick_cube", CODE, "v1", [], "r0")
    cache = tmp_path / "skills" / "orah_lib" / "__pycache__"
    cache.mkdir()
    (cache / "pick_cube.cpython-312.pyc").write_bytes(b"x")
    (cache / "other.cpython-312.pyc").write_bytes(b"x")
    lib.save_skill("pick_cube", CODE, "v2", [], "r9")
    assert not (cache / "pick_cube.cpython-312.pyc").exists()
    assert (cache / "other.cpython-312.pyc").exists()
    assert json.loads((tmp_path / "index.json").read_text())["pick_cube"]["created_in"] == "r0"
