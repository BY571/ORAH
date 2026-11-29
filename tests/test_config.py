from pathlib import Path

import pytest
import yaml

from orah import paths
from orah.config import ConfigError, WorkspaceBox, WorkspaceSector, load_config

EXAMPLE = Path(__file__).parent.parent / "examples" / "config.example.yaml"


def _write(tmp_path, mutate) -> Path:
    raw = yaml.safe_load(EXAMPLE.read_text())
    mutate(raw)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_example_config_loads():
    cfg = load_config(EXAMPLE)
    assert cfg.default_agent in cfg.agents
    assert set(cfg.cameras) == {"wrist", "overview"}
    assert list(cfg.compute) == ["my-jetson"]
    assert cfg.compute["my-jetson"].use == ["inference"]


def test_unknown_default_agent_errors(tmp_path):
    p = _write(tmp_path, lambda r: r.update(default_agent="nope"))
    with pytest.raises(ConfigError, match="default_agent"):
        load_config(p)


def test_api_agent_requires_key_env(tmp_path):
    p = _write(tmp_path, lambda r: r["agents"]["claude"].pop("key_env"))
    with pytest.raises(ConfigError, match=r"agents\.claude.*key_env"):
        load_config(p)


def test_local_agent_requires_endpoint(tmp_path):
    p = _write(tmp_path, lambda r: r["agents"]["qwen-spark"].pop("endpoint"))
    with pytest.raises(ConfigError, match=r"agents\.qwen-spark.*endpoint"):
        load_config(p)


def _box(r, **over):
    r["robot"]["workspace"] = {"x": [0.1, 0.4], "y": [-0.25, 0.25], "z": [0.0, 0.3], **over}


def test_workspace_box_still_loads(tmp_path):
    cfg = load_config(_write(tmp_path, _box))
    assert isinstance(cfg.robot.workspace, WorkspaceBox)
    assert cfg.robot.workspace.x == (0.1, 0.4)


def test_workspace_box_min_lt_max(tmp_path):
    p = _write(tmp_path, lambda r: _box(r, x=[0.3, 0.1]))
    with pytest.raises(ConfigError, match=r"robot\.workspace\.box\.x"):
        load_config(p)


def test_example_workspace_is_a_sector():
    ws = load_config(EXAMPLE).robot.workspace
    assert isinstance(ws, WorkspaceSector)
    assert (ws.radius, ws.angle, ws.z) == ((0.12, 0.35), (-60.0, 60.0), None)


@pytest.mark.parametrize(("field", "value", "msg"), [
    ("radius", [0.3, 0.1], "min must be less than max"),
    ("radius", [-0.1, 0.3], "radius min must be >= 0"),
    ("angle", [-200, 60], "angle must lie within -180..180"),
    ("angle", [60, -60], "min must be less than max"),
    ("z", [0.3, 0.3], "min must be less than max"),
])
def test_workspace_sector_is_validated(tmp_path, field, value, msg):
    p = _write(tmp_path, lambda r: r["robot"]["workspace"].update({field: value}))
    with pytest.raises(ConfigError, match=rf"robot\.workspace\.sector\.{field}: .*{msg}"):
        load_config(p)


def test_workspace_mixing_box_and_sector_keys_is_rejected(tmp_path):
    p = _write(tmp_path, lambda r: r["robot"]["workspace"].update(x=[0.1, 0.4]))
    with pytest.raises(ConfigError, match=r"robot\.workspace"):
        load_config(p)


def test_env_override_config_path(tmp_path, monkeypatch):
    p = _write(tmp_path, lambda r: None)
    monkeypatch.setenv("ORAH_CONFIG", str(p))
    assert paths.config_path() == p
    assert load_config().default_agent == "claude"


def test_env_override_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ORAH_DATA_DIR", str(tmp_path))
    assert paths.runs_dir() == tmp_path / "runs"
    assert paths.library_dir() == tmp_path / "library"


def test_missing_file_is_config_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.yaml")


def test_tests_never_touch_the_user_config_data_or_daemon():
    # tests/conftest.py isolates every test: a real config, data dir or orahd must never leak in
    import os
    import socket
    from urllib.parse import urlsplit

    import platformdirs

    from orah import paths

    assert not paths.config_path().exists()
    assert paths.config_path() != Path(platformdirs.user_config_dir("orah")) / "config.yaml"
    assert paths.data_dir() != Path(platformdirs.user_data_dir("orah"))
    url = urlsplit(os.environ["ORAH_URL"])
    with socket.socket() as s:
        assert s.connect_ex((url.hostname, url.port)) != 0  # nothing listens there


def test_non_utf8_config_is_a_config_error(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_bytes(b"agents: \xff\xfe\x00 broken")
    with pytest.raises(ConfigError, match="config.yaml"):
        load_config(p)


def test_hardware_tests_see_the_callers_config_data_and_daemon(tmp_path):
    # the autouse isolation must not hide the operator's real config from @pytest.mark.hardware
    import os
    import shutil
    import subprocess
    import sys

    shutil.copy(Path(__file__).with_name("conftest.py"), tmp_path / "conftest.py")
    (tmp_path / "test_dummy.py").write_text(
        "import os\n"
        "import pytest\n\n"
        "@pytest.mark.hardware\n"
        "def test_hw():\n"
        "    assert os.environ['ORAH_CONFIG'] == '/caller/config.yaml'\n"
        "    assert os.environ['ORAH_DATA_DIR'] == '/caller/data'\n"
        "    assert os.environ['ORAH_URL'] == 'http://127.0.0.1:9'\n\n"
        "def test_plain():\n"
        "    assert os.environ['ORAH_CONFIG'] != '/caller/config.yaml'\n"
    )
    env = {**os.environ, "ORAH_CONFIG": "/caller/config.yaml", "ORAH_DATA_DIR": "/caller/data",
           "ORAH_URL": "http://127.0.0.1:9",
           "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir",
         str(tmp_path), "-o", "markers=hardware: real", str(tmp_path)],
        check=False, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "2 passed" in r.stdout


def test_many_images_for_a_local_agent_warn_but_load(tmp_path):
    def mutate(raw):
        raw["agents"]["qwen-spark"]["max_images_in_context"] = 13
    with pytest.warns(UserWarning, match="max_images_in_context"):
        cfg = load_config(_write(tmp_path, mutate))
    assert cfg.agents["qwen-spark"].max_images_in_context == 13


def test_twelve_images_or_an_api_agent_do_not_warn(tmp_path, recwarn):
    def mutate(raw):
        raw["agents"]["qwen-spark"]["max_images_in_context"] = 12
        raw["agents"]["claude"]["max_images_in_context"] = 30
    load_config(_write(tmp_path, mutate))
    assert not [w for w in recwarn if "max_images_in_context" in str(w.message)]


SPARK_RECIPE = Path(__file__).parent.parent / "recipes" / "dgx-spark-qwen3.8-flash-next.md"


def _recipe_agent():
    text = SPARK_RECIPE.read_text()
    block = text.split("```yaml\n", 1)[1].split("```", 1)[0]
    return yaml.safe_load(block)["agents"]["qwen-spark"], block


@pytest.mark.parametrize("source", ["example", "recipe"])
def test_spark_agent_bounds_thinking_by_default(source):
    if source == "example":
        agent = yaml.safe_load(EXAMPLE.read_text())["agents"]["qwen-spark"]
        text = EXAMPLE.read_text()
    else:
        agent, text = _recipe_agent()
    assert agent["max_tokens"] == 8192
    assert agent["extra_body"] == {"thinking_budget": 4096}
    assert "# extra_body: {chat_template_kwargs: {enable_thinking: false}}" in text
    assert "reasoning_effort: low" in text


def test_spark_recipe_warns_about_presence_penalty_and_the_first_image():
    text = " ".join(SPARK_RECIPE.read_text().split())
    assert "presence_penalty" in text and "400" in text
    assert "35 s" in text



def test_claude_and_gpt_are_built_in_and_a_config_entry_replaces_them(tmp_path):
    def only_local(r):
        r["agents"] = {"qwen-spark": r["agents"]["qwen-spark"]}
        r["default_agent"] = "qwen-spark"

    cfg = load_config(_write(tmp_path, only_local))
    assert cfg.agents["claude"].model == "claude-opus-5-5" and cfg.agents["claude"].effort == "high"
    assert cfg.agents["gpt"].key_env == "OPENAI_API_KEY"
    assert cfg.builtin("claude") and not cfg.builtin("qwen-spark")

    def own_claude(r):
        r["agents"]["claude"] = {"kind": "api", "provider": "anthropic",
                                 "model": "claude-sonnet-5-5", "key_env": "MY_KEY"}

    cfg = load_config(_write(tmp_path, own_claude))
    assert cfg.agents["claude"].model == "claude-sonnet-5-5" and cfg.agents["claude"].effort is None
    assert not cfg.builtin("claude")


def test_a_built_in_agent_can_be_the_default(tmp_path):
    cfg = load_config(_write(tmp_path, lambda r: r.update(default_agent="gpt")))
    assert cfg.default_agent == "gpt"
