"""Config and data locations."""

import os
from pathlib import Path

import platformdirs


def config_path() -> Path:
    env = os.environ.get("ORAH_CONFIG")
    if env:
        return Path(env).expanduser()
    return Path(platformdirs.user_config_dir("orah")) / "config.yaml"


def data_dir() -> Path:
    env = os.environ.get("ORAH_DATA_DIR")
    if env:
        return Path(env).expanduser()
    return Path(platformdirs.user_data_dir("orah"))


def runs_dir() -> Path:
    return data_dir() / "runs"


def library_dir() -> Path:
    return data_dir() / "library"
