from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from typing import Any

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class ConfigError(Exception):
    """Raised when configuration cannot be loaded or resolved."""


def _resolve_env_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _resolve_env_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_resolve_env_values(item) for item in value]
    if isinstance(value, str):
        resolved = Template(value).safe_substitute(os.environ)
        return resolved
    return value


def _resolve_special_values(config: dict[str, Any]) -> dict[str, Any]:
    data_range = config.get("data_range", {})
    if data_range.get("end_date") == "today":
        data_range["end_date"] = datetime.now(UTC).date().isoformat()
    config["data_range"] = data_range
    return config


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    dotenv_path = path.parent.parent / ".env"
    load_dotenv(dotenv_path=dotenv_path if dotenv_path.exists() else None, override=True)

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    config = _resolve_env_values(config)
    config = _resolve_special_values(config)

    database_path = config.get("database", {}).get("path")
    if not database_path:
        raise ConfigError("database.path is required in config")

    config["_meta"] = {
        "config_path": str(path),
        "project_root": str(path.parent.parent),
    }

    return config
