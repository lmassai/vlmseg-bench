"""Configuration loading."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "default.yaml"
DEFAULT_LABELS = PACKAGE_ROOT / "configs" / "labels.yaml"


def _deep_update(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Load the default configuration, then an optional user file, then explicit overrides."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path is not None:
        _deep_update(cfg, _read_user_config(Path(path)))
    if overrides:
        _deep_update(cfg, copy.deepcopy(overrides))
    return cfg


def _read_user_config(path: Path, seen: tuple = ()) -> dict:
    """A user configuration file; "base: other.yaml" (relative to the file) is read first, so that a
    file can change only a few settings of another one (e.g. the output folder)."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"configuration files that include each other: {path}")
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    base = user.pop("base", None)
    if not base:
        return user
    merged = _read_user_config(path.parent / base, seen + (path,))
    return _deep_update(merged, user)


def load_labels(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_LABELS, encoding="utf-8") as f:
        return yaml.safe_load(f)


def work_dir(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["work"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
