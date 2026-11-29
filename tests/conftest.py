import pytest

from orah.backends.fake import FakeArm, FakeCamera
from orah.config import OrahConfig


@pytest.fixture(autouse=True)
def _isolated(request, tmp_path_factory, monkeypatch):
    """No test reads the user's config, writes the user's data dir or reaches a real orahd:
    ORAH_CONFIG names a missing file, ORAH_DATA_DIR a temp dir, ORAH_URL a closed port.
    Tests that need their own set them again with monkeypatch. Tests marked `hardware` keep
    the caller's environment: they run against the operator's real config and arm."""
    if request.node.get_closest_marker("hardware") is not None:
        return
    base = tmp_path_factory.mktemp("orah-isolated")
    monkeypatch.setenv("ORAH_CONFIG", str(base / "missing-config.yaml"))
    monkeypatch.setenv("ORAH_DATA_DIR", str(base / "data"))
    monkeypatch.setenv("ORAH_URL", f"http://127.0.0.1:{_closed_port()}")
    for name in ("ORAH_RUN_ID", "ORAH_CLIENT", "ORAH_FAKE_FAIL_CONNECT"):
        monkeypatch.delenv(name, raising=False)


def _closed_port() -> int:
    import socket

    with socket.socket() as s:  # bound then closed: nothing listens there afterwards
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


DAEMON_HOME = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -60.0,
    "elbow_flex": 60.0,
    "wrist_flex": 0.0,
    "wrist_roll": 0.0,
    "gripper": 0.0,
}


def daemon_config(**robot_over) -> OrahConfig:
    robot = {
        "backend": "fake",
        "port": "/dev/ttyFAKE0",
        "robot_id": "test",
        "workspace": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5)},
        "max_joint_speed_dps": 60.0,
        "home": {**DAEMON_HOME, "shoulder_lift": -50.0, "elbow_flex": 50.0},
    }
    robot.update(robot_over)
    return OrahConfig.model_validate(
        {
            "agents": {"a": {"kind": "api", "provider": "anthropic", "model": "m", "key_env": "K"}},
            "default_agent": "a",
            "robot": robot,
            "cameras": {},
            "daemon": {"heartbeat_timeout_s": 5.0},
        }
    )


@pytest.fixture
def daemon_factory(tmp_path):
    """Build a TestClient over an orahd app with fake backends; `.app.state` exposes them."""
    from fastapi.testclient import TestClient

    from orah.daemon.app import create_app

    clients = []

    def make(arm=None, cameras=None, tick_s=0.005):
        if arm is None:
            arm = FakeArm(initial=DAEMON_HOME)
            arm.connect()
        if cameras is None:
            cameras = {"wrist": FakeCamera("wrist"), "overview": FakeCamera("overview")}
        app = create_app(
            daemon_config(), arm=arm, cameras=cameras, runs_dir=tmp_path / "runs", tick_s=tick_s
        )
        client = TestClient(app, base_url="http://127.0.0.1:8765")
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for c in clients:
        c.__exit__(None, None, None)


@pytest.fixture
def daemon_client(daemon_factory):
    return daemon_factory()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live_daemon(tmp_path):
    """Real uvicorn orahd with fake backends on a free port. Yields (url, app)."""
    import threading
    import time

    import uvicorn

    from orah.daemon.app import create_app

    arm = FakeArm(initial=DAEMON_HOME)
    arm.connect()
    cfg = daemon_config()
    cfg.daemon.heartbeat_timeout_s = 0.6
    app = create_app(
        cfg, arm=arm, cameras={"wrist": FakeCamera("wrist")},
        runs_dir=tmp_path / "runs", tick_s=0.005,
    )
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("live orahd did not start")
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{port}", app
    finally:
        server.should_exit = True
        t.join(5)
        app.state.shutdown()


# ---- scripted model for agent loop / engine tests (Task 13) ----------------------------


class ScriptedModel:
    """A ChatModel that replays scripted assistant messages and records what it was sent.

    Each script item is a Message or a callable(messages, tools) -> Message. `calls` holds a
    snapshot (messages, tool names) per completion.
    """

    def __init__(self, script, on_call=None):
        self.script = list(script)
        self.calls = []
        self.on_call = on_call

    def complete(self, messages, tools):
        import copy

        self.calls.append((copy.deepcopy(messages), [t.name for t in tools]))
        if self.on_call:
            self.on_call()
        if not self.script:
            raise AssertionError("ScriptedModel ran out of script")
        item = self.script.pop(0)
        return item(messages, tools) if callable(item) else item


_call_ids = iter(range(1, 1_000_000))


def say(text="", *calls):
    """An assistant message with tool calls given as (name, args) pairs."""
    from orah.models import Message, ToolCall

    return Message(role="assistant", text=text, tool_calls=[
        ToolCall(f"call_{next(_call_ids)}", name, args) for name, args in calls])


@pytest.fixture(autouse=True)
def _no_auto_orahd(request, monkeypatch):
    """CLI tests never start a real orahd or a browser; tests of the launcher opt out."""
    if request.node.get_closest_marker("launcher") or request.node.get_closest_marker("hardware"):
        return
    import webbrowser

    import orah.launcher

    monkeypatch.setattr(orah.launcher, "ensure_orahd", lambda *a, **k: None)
    monkeypatch.setattr(webbrowser, "open", lambda *a, **k: True)


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """CLI tests never read your real .env files (they would put real keys in the tests)."""
    import orah.envfile

    monkeypatch.setattr(orah.envfile, "env_files", list)
