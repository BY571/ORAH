from orah.envfile import load_env, parse


def test_parse_reads_keys_quotes_comments_and_export():
    text = ('# keys\nANTHROPIC_API_KEY=sk-ant-1\nexport OPENAI_API_KEY="sk-2"\n'
            "EMPTY=\nNOTE='a # b'\nTRAIL=v # comment\nbad line\n")
    assert parse(text) == {"ANTHROPIC_API_KEY": "sk-ant-1", "OPENAI_API_KEY": "sk-2",
                           "NOTE": "a # b", "TRAIL": "v"}


def test_load_env_never_overrides_and_the_first_file_wins(tmp_path):
    first, second = tmp_path / "a.env", tmp_path / "b.env"
    first.write_text("A=from-first\nB=from-first\n")
    second.write_text("B=from-second\nC=from-second\n")
    env = {"A": "exported"}
    loaded = load_env([first, tmp_path / "missing.env", second], env)
    assert env == {"A": "exported", "B": "from-first", "C": "from-second"}
    assert loaded == ["B", "C"]


def test_an_empty_exported_variable_is_filled_from_the_file(tmp_path):
    f = tmp_path / ".env"
    f.write_text("K=from-file\n")
    env = {"K": ""}
    load_env([f], env)
    assert env["K"] == "from-file"
