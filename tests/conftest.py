import pytest

from orah.backends.fake import FakeArm, FakeCamera
from orah.config import OrahConfig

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
