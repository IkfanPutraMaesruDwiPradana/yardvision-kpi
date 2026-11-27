"""Load ``configs/config.yaml`` and environment variables (``.env``)."""
from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any, Mapping

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or invalid."""


def _deep_update(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    path: str | os.PathLike[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    load_env: bool = True,
) -> dict[str, Any]:
    """Read the YAML config, optionally merging ``overrides`` and loading ``.env``.

    Args:
        path: Path to a YAML config. Defaults to ``configs/config.yaml``.
        overrides: Nested dict merged on top of the file contents.
        load_env: Whether to load ``.env`` from the project root.

    Returns:
        The configuration dictionary.
    """
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        raise ConfigError(f"Config file not found: {cfg_path}")
    if load_env:
        env_file = PROJECT_ROOT / ".env"
        if env_file.is_file():
            load_dotenv(env_file, override=False)
            logger.debug("Loaded environment from %s", env_file)
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {cfg_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise ConfigError(f"Top-level YAML in {cfg_path} must be a mapping")
    if overrides:
        cfg = _deep_update(cfg, overrides)
    for section in ("paths", "vision", "kpi", "forecasting"):
        if section not in cfg:
            raise ConfigError(f"Missing required config section: '{section}'")
    return cfg


def resolve_path(p: str | os.PathLike[str], root: Path | None = None) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    path = Path(p)
    return path if path.is_absolute() else (root or PROJECT_ROOT) / path


def get_env(name: str, required: bool = False) -> str | None:
    """Return an environment variable; raise ``ConfigError`` if required and empty."""
    value = os.getenv(name)
    if required and not value:
        raise ConfigError(
            f"Environment variable {name} is not set. Copy .env.example to .env and fill it in."
        )
    return value or None
