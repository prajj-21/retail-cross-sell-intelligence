"""Configuration loading.

Features
--------
* YAML files with ``extends: other.yaml`` inheritance (deep merge).
* ``${ENV_VAR:default}`` interpolation so secrets / environment specifics never
  live in the repository.
* A thin ``Config`` wrapper with dotted-path access: ``cfg.get("models.als.factors")``.
"""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::([^}]*))?\}")


def _interpolate(value: Any) -> Any:
    """Replace ${VAR:default} tokens with environment values (recursively)."""
    if isinstance(value, str):
        def repl(m: re.Match) -> str:
            return os.environ.get(m.group(1), m.group(2) if m.group(2) is not None else "")
        new = _ENV_PATTERN.sub(repl, value)
        # Preserve YAML typing for fully-substituted scalars (e.g. "true", "10")
        if new != value and _ENV_PATTERN.fullmatch(value):
            try:
                return yaml.safe_load(new)
            except yaml.YAMLError:
                return new
        return new
    if isinstance(value, dict):
        return {k: _interpolate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v) for v in value]
    return value


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``. Lists are replaced."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_raw(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    parent = data.pop("extends", None)
    if parent:
        base = _load_raw((path.parent / parent).resolve())
        data = deep_merge(base, data)
    return data


class Config:
    """Immutable-ish dictionary wrapper with dotted access."""

    def __init__(self, data: dict, source_path: str | None = None):
        self._data = data
        self.source_path = source_path

    # ------------------------------------------------------------------ access
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return default
        return node

    def require(self, dotted: str) -> Any:
        sentinel = object()
        val = self.get(dotted, sentinel)
        if val is sentinel:
            raise KeyError(f"Missing required configuration key: '{dotted}'")
        return val

    def section(self, dotted: str) -> dict:
        return copy.deepcopy(self.get(dotted, {}) or {})

    def with_overrides(self, overrides: dict) -> "Config":
        return Config(deep_merge(self._data, overrides), self.source_path)

    @property
    def data(self) -> dict:
        return copy.deepcopy(self._data)

    @property
    def environment(self) -> str:
        return str(self.get("project.environment", "unknown"))

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config(env={self.environment}, source={self.source_path})"


def load_config(path_or_name: str | os.PathLike, overrides: dict | None = None) -> Config:
    """Load a config by path, or by short name (``demo`` -> ``configs/demo.yaml``)."""
    p = Path(path_or_name)
    if not p.suffix:
        p = repo_root() / "configs" / f"{p.name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    raw = _interpolate(_load_raw(p.resolve()))
    cfg = Config(raw, str(p))
    if overrides:
        cfg = cfg.with_overrides(overrides)
    return cfg


def repo_root() -> Path:
    """Repository root: honours RCSI_REPO_ROOT, else walks up from this file."""
    env = os.environ.get("RCSI_REPO_ROOT")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs").is_dir():
            return parent
    return Path.cwd()
