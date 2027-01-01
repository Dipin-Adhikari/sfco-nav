"""YAML configuration loader for SFCo-Nav (works with OmegaConf or standalone PyYAML)."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import yaml

DEFAULT_SFCO_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"


class ConfigNode(dict):
    """Attribute-accessible recursive dictionary compatible with OmegaConf-style dot access."""

    def __init__(self, data: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        if data:
            for k, v in data.items():
                self[k] = self._wrap(v)

    @classmethod
    def _wrap(cls, value: Any) -> Any:
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._wrap(item) for item in value]
        return value

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(f"Config has no attribute '{key}'") from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = self._wrap(value)

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, self._wrap(value))

    def copy_deep(self) -> "ConfigNode":
        return ConfigNode(copy.deepcopy(self.to_plain_dict()))

    def to_plain_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self.items():
            if isinstance(v, ConfigNode):
                out[k] = v.to_plain_dict()
            elif isinstance(v, list):
                out[k] = [item.to_plain_dict() if isinstance(item, ConfigNode) else item for item in v]
            else:
                out[k] = v
        return out


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _parse_scalar(raw: str) -> Any:
    try:
        return yaml.safe_load(raw)
    except Exception:
        return raw


def _apply_dotlist_overrides(data: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    result = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override '{item}' must be in 'key.subkey=value' format.")
        key_path, raw_val = item.split("=", 1)
        parts = [p.strip() for p in key_path.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid empty key in override '{item}'.")
        cursor = result
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = _parse_scalar(raw_val)
    return result


def load_sfco_config(
    config_path: Optional[Union[str, Path]] = None,
    profile_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Iterable[str]] = None,
    data_root: Optional[Union[str, Path]] = None,
) -> ConfigNode:
    """Load default SFCo-Nav YAML config, optionally merge a profile and CLI dotlist overrides."""
    base_path = Path(config_path) if config_path is not None else DEFAULT_SFCO_CONFIG
    if not base_path.is_file():
        raise FileNotFoundError(f"SFCo-Nav config not found: {base_path}")

    with base_path.open("r", encoding="utf-8") as f:
        raw_base = yaml.safe_load(f) or {}

    if profile_path is not None:
        p_path = Path(profile_path)
        if not p_path.is_file():
            raise FileNotFoundError(f"SFCo-Nav profile config not found: {p_path}")
        with p_path.open("r", encoding="utf-8") as f:
            raw_prof = yaml.safe_load(f) or {}
        raw_base = _deep_merge(raw_base, raw_prof)

    env_root = os.environ.get("SEE2SEEK_DATA_ROOT")
    if data_root is not None:
        raw_base.setdefault("env", {})["data_root"] = str(data_root)
    elif env_root:
        raw_base.setdefault("env", {})["data_root"] = env_root

    if overrides:
        raw_base = _apply_dotlist_overrides(raw_base, overrides)

    return ConfigNode(raw_base)
