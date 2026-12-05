"""Configuration and project-relative path helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the repository root directory containing config.yaml."""
    return Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration using project-relative paths."""
    root = get_project_root()
    cfg_file = Path(config_path) if config_path else root / "config.yaml"
    if not cfg_file.is_absolute():
        cfg_file = root / cfg_file
    with cfg_file.open("r", encoding="utf-8") as fh:
        cfg: Dict[str, Any] = yaml.safe_load(fh)
    cfg["_project_root"] = str(root)
    return cfg


def resolve_path(relative_or_path: str | Path, config: Dict[str, Any] | None = None) -> Path:
    """Resolve a path relative to the project root without hardcoding absolute paths."""
    p = Path(relative_or_path)
    if p.is_absolute():
        return p
    root = Path(config["_project_root"]) if config and "_project_root" in config else get_project_root()
    return root / p
