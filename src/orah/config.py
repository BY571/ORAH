"""Pydantic config models and loader."""

import warnings
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Tag,
    ValidationError,
    field_validator,
    model_validator,
)

from orah import paths


class ConfigError(Exception):
    pass


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


LOCAL_MAX_IMAGES = 12  # above this a local agent gets a warning, not an error


class AgentCfg(_Model):
    kind: Literal["api", "local"]
    # anthropic: Claude; openai: OpenAI's own models (Responses API); openai_compat: any chat
    # completions server (vLLM, llama.cpp, Ollama, ...)
    provider: Literal["anthropic", "openai", "openai_compat"]
    model: str
    endpoint: str | None = None
    key_env: str | None = None
    runs_on: str | None = None
    max_images_in_context: int = 6
    extra_body: dict[str, Any] = {}  # merged into each request, e.g. chat_template_kwargs
    timeout_s: float | None = None  # per request; None means 120 for api, 600 for local
    max_tokens: int | None = None
    temperature: float | None = None  # openai_compat only
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None  # anthropic, openai
    # openai_compat: where camera images from a tool result go. inline: inside the tool message,
    # the layout of the Qwen chat templates and of TRL tool rollouts; user_message: in a user
    # message after the tool messages, for servers that reject images in tool messages (OpenAI's
    # own API). None means inline for local agents, user_message for api agents
    tool_images: Literal["inline", "user_message"] | None = None

    @model_validator(mode="after")
    def _check(self) -> "AgentCfg":
        if self.kind == "api" and not self.key_env:
            raise ValueError("key_env is required for kind 'api'")
        if self.kind == "local" and not self.endpoint:
            raise ValueError("endpoint is required for kind 'local'")
        if self.kind == "local" and self.max_images_in_context > LOCAL_MAX_IMAGES:
            warnings.warn(
                f"max_images_in_context is {self.max_images_in_context} for a local agent; more "
                f"than {LOCAL_MAX_IMAGES} images per request can make a local server slow or "
                "refuse the request", stacklevel=2)
        if self.timeout_s is None:
            self.timeout_s = 600.0 if self.kind == "local" else 120.0
        if self.tool_images is None:
            self.tool_images = "inline" if self.kind == "local" else "user_message"
        return self


class WorkspaceBox(_Model):
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    @field_validator("x", "y", "z")
    @classmethod
    def _min_lt_max(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] >= v[1]:
            raise ValueError(f"min must be less than max, got {v}")
        return v


class WorkspaceSector(_Model):
    """A slice of a ring around the base's turning axis (the shoulder_pan axis).

    radius: metres from the axis where it meets the table, measured straight (in 3D), so it
    bounds height too; angle: degrees of the direction from the axis, 0 = straight ahead (+x),
    positive = the robot's left (+y). z (optional, metres up): when set, radius is measured
    horizontally instead and z bounds the height (the older cylinder form).
    """

    radius: tuple[float, float]
    angle: tuple[float, float]
    z: tuple[float, float] | None = None

    @field_validator("radius", "angle", "z")
    @classmethod
    def _min_lt_max(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is not None and v[0] >= v[1]:
            raise ValueError(f"min must be less than max, got {v}")
        return v

    @field_validator("radius")
    @classmethod
    def _radius_nonnegative(cls, v: tuple[float, float]) -> tuple[float, float]:
        if v[0] < 0:
            raise ValueError(f"radius min must be >= 0, got {v}")
        return v

    @field_validator("angle")
    @classmethod
    def _angle_in_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not all(-180.0 <= a <= 180.0 for a in v):
            raise ValueError(f"angle must lie within -180..180 degrees, got {v}")
        return v


def _workspace_kind(v: Any) -> str:
    if isinstance(v, WorkspaceSector) or (isinstance(v, dict) and "radius" in v):
        return "sector"
    return "box"


Workspace = Annotated[
    Annotated[WorkspaceBox, Tag("box")] | Annotated[WorkspaceSector, Tag("sector")],
    Discriminator(_workspace_kind),
]


MAX_JOINT_OFFSET_DEG = 15.0


class RobotCfg(_Model):
    backend: Literal["lerobot", "fake"]
    port: str
    robot_id: str
    calibration_dir: Path | None = None
    workspace: Workspace  # a box {x, y, z} or a sector {radius, angle, z}
    table_z: float = 0.0
    table_margin: float = 0.01
    max_joint_speed_dps: float = 60.0
    max_ee_speed_mps: float = 0.10
    home: dict[str, float]
    # degrees added to a joint's reading (and taken off its goals) where this arm's zero sits
    # off the URDF's; measured by touching the table, see the README
    joint_offsets: dict[str, float] = {}

    @field_validator("joint_offsets")
    @classmethod
    def _offsets(cls, v: dict[str, float]) -> dict[str, float]:
        arm = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        for name, deg in v.items():
            if name not in arm:
                raise ValueError(f"joint_offsets: {name!r} is not an arm joint {arm}")
            if not abs(deg) <= MAX_JOINT_OFFSET_DEG:
                raise ValueError(f"joint_offsets: {name} = {deg} is beyond "
                                 f"±{MAX_JOINT_OFFSET_DEG}°; recalibrate the arm instead")
        return v


class CameraCfg(_Model):
    backend: Literal["opencv", "fake"]
    device: str
    width: int = 640
    height: int = 480
    fps: int = 30
    rotation: Literal[0, 90, 180, -90] = 0
    fourcc: str | None = "MJPG"


class ComputeCfg(_Model):
    kind: Literal["jetson", "egpu", "local_gpu", "remote_server"]
    reach: str
    use: list[Literal["inference", "training"]]
    description: str = ""


class DaemonCfg(_Model):
    host: str = "127.0.0.1"
    port: int = 8765
    heartbeat_timeout_s: float = 1.0


# Agents every config has without listing them; an entry of the same name in the config
# replaces the built-in one. They need only their key (in the environment or a .env file).
BUILTIN_AGENTS: dict[str, dict[str, Any]] = {
    "claude": {"kind": "api", "provider": "anthropic", "model": "claude-opus-5-5",
               "key_env": "ANTHROPIC_API_KEY", "effort": "high", "max_images_in_context": 12},
    "gpt": {"kind": "api", "provider": "openai", "model": "gpt-6.2-astra",
            "key_env": "OPENAI_API_KEY", "effort": "high", "max_images_in_context": 12},
}


class OrahConfig(_Model):
    agents: dict[str, AgentCfg]
    default_agent: str
    robot: RobotCfg
    cameras: dict[str, CameraCfg]
    compute: dict[str, ComputeCfg] = {}
    daemon: DaemonCfg = DaemonCfg()

    @model_validator(mode="before")
    @classmethod
    def _builtin_agents(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("agents", {}), dict):
            data = dict(data, agents={**BUILTIN_AGENTS, **(data.get("agents") or {})})
        return data

    def builtin(self, name: str) -> bool:
        """True for a built-in agent the config does not replace."""
        return name in BUILTIN_AGENTS and self.agents[name] == AgentCfg(**BUILTIN_AGENTS[name])

    @model_validator(mode="after")
    def _check(self) -> "OrahConfig":
        if self.default_agent not in self.agents:
            raise ValueError(f"default_agent {self.default_agent!r} is not in agents")
        return self


def _format(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def load_config(path: Path | None = None) -> OrahConfig:
    path = Path(path) if path is not None else paths.config_path()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from None
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path} is not UTF-8 text: {exc}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    try:
        return OrahConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format(exc)) from None
