from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class ModelPrepareConfig:
    artifact_source: str | None = None
    artifact_base_url: str | None = None
    cache_dir: str = "./models"
    auto_download: bool = False
    local_files_only: bool = False
    preflight: bool = True
    revision: str | None = None
    local_model_dir: str | None = None
    download_timeout_seconds: float | None = None
    modelscope_model_id: str | None = None


class ModelPrepareConfigConflict(ValueError):
    pass


LEGACY_FIELD_MAP = {
    "artifact_source": "artifact_source",
    "artifact_base_url": "artifact_base_url",
    "model_cache_dir": "cache_dir",
    "local_files_only": "local_files_only",
    "revision": "revision",
    "local_model_dir": "local_model_dir",
    "download_timeout_seconds": "download_timeout_seconds",
    "modelscope_model_id": "modelscope_model_id",
}


def _coerce_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


def _normalize_prepare_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(values)
    for field_name in ("auto_download", "local_files_only", "preflight"):
        if field_name in normalized:
            normalized[field_name] = _coerce_bool(normalized[field_name], field_name)
    return normalized


def resolve_model_prepare_config(
    model_config: Mapping[str, Any],
    *,
    global_defaults: Mapping[str, Any] | None = None,
    backend_defaults: Mapping[str, Any] | None = None,
) -> ModelPrepareConfig:
    values: dict[str, Any] = {}
    if global_defaults:
        values.update(_normalize_prepare_mapping(global_defaults))
    if backend_defaults:
        values.update(_normalize_prepare_mapping(backend_defaults))

    model_prepare = _normalize_prepare_mapping(model_config.get("model_prepare") or {})
    legacy_values = {}
    for legacy_name, prepare_name in LEGACY_FIELD_MAP.items():
        if legacy_name in model_config:
            legacy_values[prepare_name] = model_config[legacy_name]

    legacy_values = _normalize_prepare_mapping(legacy_values)
    for field_name, legacy_value in legacy_values.items():
        if field_name in model_prepare and model_prepare[field_name] != legacy_value:
            raise ModelPrepareConfigConflict(
                f"model_prepare.{field_name} conflicts with legacy flat field "
                f"for {field_name}"
            )

    values.update(model_prepare)
    values.update(legacy_values)
    return ModelPrepareConfig(**values)


def load_global_model_prepare_defaults(
    config_dir: str | Path,
    *,
    source: str | None = None,
) -> dict[str, Any]:
    defaults_path = Path(config_dir) / "model_prepare.yaml"
    if not defaults_path.exists():
        return {}

    with defaults_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    values = dict(payload.get("defaults") or {})
    if source:
        values.update((payload.get("sources") or {}).get(source) or {})
    return values
