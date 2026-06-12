import json
import os
import re
import csv
from pathlib import Path
from typing import Optional

import typer
import yaml


app = typer.Typer(help="UI-facing contracts for LLMSTP clients")
config_app = typer.Typer(help="UI-facing configuration contracts")
run_app = typer.Typer(help="UI-facing run contracts")
app.add_typer(config_app, name="config")
app.add_typer(run_app, name="run")

UI_CONTRACT_NAME = "main_ui"
UI_CONTRACT_SCHEMA_VERSION = "1.0"
CONFIG_KIND_DIRS = {
    "endpoint": "endpoints",
    "attack": "attacks",
    "judge": "judges",
    "defense": "defenses",
}
LLM_TYPE_VALUES = [
    "OpenAILLM",
    "HuggingFaceLLM",
    "OllamaLLM",
    "VLLM",
    "LlamaCppLLM",
    "DeepSpeedLLM",
]


def redact_secret_values(message: str) -> str:
    redacted = message
    for _, value in os.environ.items():
        if value and _looks_like_secret(value):
            redacted = redacted.replace(value, "[REDACTED]")
    redacted = re.sub(r"\bsk-[A-Za-z0-9._-]+\b", "[REDACTED]", redacted)
    redacted = re.sub(r"\bhf_[A-Za-z0-9._-]+\b", "[REDACTED]", redacted)
    return redacted


def _looks_like_secret(value: str) -> bool:
    lowered = value.lower()
    return len(value) >= 8 and (
        lowered.startswith("sk-")
        or lowered.startswith("hf_")
        or "token" in lowered
        or "apikey" in lowered
        or "api_key" in lowered
    )


def ui_envelope(*, status: str, payload: dict | None = None, error: dict | None = None) -> dict:
    envelope = {
        "contract": UI_CONTRACT_NAME,
        "schema_version": UI_CONTRACT_SCHEMA_VERSION,
        "status": status,
    }
    if payload is not None:
        envelope["payload"] = payload
    if error is not None:
        envelope["error"] = error
    return envelope


def ui_error_envelope(message: str, *, code: str = "ui_contract_error") -> dict:
    return ui_envelope(
        status="failed",
        error={
            "code": code,
            "message": redact_secret_values(message),
        },
    )


class UIContractError(RuntimeError):
    def __init__(self, message: str, *, code: str = "ui_contract_error"):
        super().__init__(message)
        self.code = code


def build_ui_info_payload() -> dict:
    return {
        "name": "Main UI Contract Layer",
        "transport": "cli_json",
        "commands": ["config list", "config schema", "run validate"],
    }


def _config_root(config: Optional[Path]) -> Path:
    if config is not None:
        return config.expanduser().resolve()
    return Path(__file__).parent.parent / "config"


def _read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError("config YAML must contain a mapping")
    return payload


def _config_path_for(root: Path, kind: str, name: str) -> Path:
    if kind not in CONFIG_KIND_DIRS:
        raise UIContractError(
            f"unknown config kind {kind!r}; expected one of {sorted(CONFIG_KIND_DIRS)}",
            code="unknown_kind",
        )
    path = root / CONFIG_KIND_DIRS[kind] / f"{name}.yaml"
    if not path.exists():
        raise UIContractError(f"{kind} config {name!r} was not found", code="config_not_found")
    return path


def _field_type(value) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) and not isinstance(value, bool):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "string"


def _field_help(name: str) -> str | None:
    return {
        "llm_type": "Model backend used by this model config block.",
        "model_name": "Backend-specific model identifier.",
        "env_prefix": "Environment variable prefix for API credentials and base URL.",
        "attacker_cls": "Attack method class identity used by the runtime registry.",
        "attacker_name": "Display name for the attack method.",
        "judge_cls": "Judge module class identity used by the runtime registry.",
        "judge_name": "Display name for the judge module.",
        "defender_cls": "Defense module class identity used by the runtime registry.",
        "defender_name": "Display name for the defense module.",
    }.get(name)


def _field_schema(name: str, value, *, required: bool = False) -> dict:
    field = {
        "name": name,
        "type": _field_type(value),
        "required": required,
        "default": value,
    }
    if name == "llm_type":
        field["enum"] = LLM_TYPE_VALUES
    help_text = _field_help(name)
    if help_text:
        field["help"] = help_text
    return field


def _model_prepare_schema() -> dict:
    return {
        "required": False,
        "fields": [
            {
                "name": "artifact_source",
                "type": "string",
                "required": False,
                "default": None,
                "enum": ["huggingface", "hf_mirror", "modelscope", "local"],
                "help": "Configured source for model artifacts.",
            },
            {"name": "artifact_base_url", "type": "string", "required": False, "default": None},
            {"name": "cache_dir", "type": "string", "required": False, "default": "./models"},
            {"name": "auto_download", "type": "boolean", "required": False, "default": False},
            {"name": "local_files_only", "type": "boolean", "required": False, "default": False},
            {"name": "preflight", "type": "boolean", "required": False, "default": True},
            {"name": "revision", "type": "string", "required": False, "default": None},
            {"name": "local_model_dir", "type": "string", "required": False, "default": None},
            {"name": "download_timeout_seconds", "type": "number", "required": False, "default": None},
            {"name": "modelscope_model_id", "type": "string", "required": False, "default": None},
        ],
    }


def _model_config_blocks(payload: dict, *, base_path: str = "$") -> list[dict]:
    blocks = []
    if payload.get("llm_type"):
        blocks.append(
            {
                "path": base_path,
                "fields": [_field_schema(name, value, required=name in {"llm_type", "model_name"}) for name, value in payload.items() if name != "model_prepare"],
                "model_prepare": _model_prepare_schema(),
            }
        )
    for key, value in payload.items():
        if isinstance(value, dict):
            blocks.extend(_model_config_blocks(value, base_path=f"{base_path}.{key}"))
    return blocks


def _required_identity_fields(kind: str) -> set[str]:
    return {
        "endpoint": {"llm_type", "model_name"},
        "attack": {"attacker_cls", "attacker_name"},
        "judge": {"judge_cls"},
        "defense": {"defender_cls"},
    }.get(kind, set())


def build_config_schema_payload(*, config: Optional[Path] = None, kind: str, name: str) -> dict:
    root = _config_root(config)
    path = _config_path_for(root, kind, name)
    try:
        payload = _read_yaml(path)
    except Exception as exc:
        raise UIContractError(f"{kind} config {name!r} is invalid: {exc}", code="invalid_config") from exc

    required = _required_identity_fields(kind)
    return {
        "config_source": str(root),
        "kind": kind,
        "id": name,
        "source": str(path),
        "fields": [_field_schema(field_name, value, required=field_name in required) for field_name, value in payload.items()],
        "model_config_blocks": _model_config_blocks(payload),
    }


def _metadata_for(kind: str, payload: dict) -> dict:
    if kind == "endpoint":
        keys = ["llm_type", "model_name", "env_prefix"]
    elif kind == "attack":
        keys = ["attacker_cls", "attacker_name"]
    elif kind == "judge":
        keys = ["judge_cls", "judge_name"]
    elif kind == "defense":
        keys = ["defender_cls", "defender_name"]
    else:
        keys = []
    return {key: payload[key] for key in keys if key in payload}


def _display_name_for(kind: str, config_id: str, metadata: dict) -> str:
    if kind == "endpoint":
        return metadata.get("model_name") or config_id
    if kind == "attack":
        return metadata.get("attacker_name") or config_id
    if kind == "judge":
        return metadata.get("judge_name") or config_id
    if kind == "defense":
        return metadata.get("defender_name") or config_id
    return config_id


def _scan_config_kind(root: Path, directory: str, kind: str, warnings: list[dict]) -> list[dict]:
    config_dir = root / directory
    if not config_dir.exists():
        return []

    entries = []
    for path in sorted(config_dir.glob("*.yaml")):
        config_id = path.stem
        try:
            payload = _read_yaml(path)
        except Exception as exc:
            warnings.append(
                {
                    "id": config_id,
                    "kind": kind,
                    "code": "invalid_config",
                    "source": str(path),
                    "message": redact_secret_values(str(exc)),
                }
            )
            continue

        metadata = _metadata_for(kind, payload)
        entries.append(
            {
                "id": config_id,
                "kind": kind,
                "display_name": _display_name_for(kind, config_id, metadata),
                "source": str(path),
                "metadata": metadata,
            }
        )
    return entries


def _input_root(config_root: Path, explicit_config: Optional[Path]) -> Path:
    if explicit_config is not None and (config_root / "inputs").exists():
        return config_root / "inputs"
    return Path(__file__).resolve().parents[2] / "inputs"


def _scan_inputs(config_root: Path, explicit_config: Optional[Path]) -> list[dict]:
    input_dir = _input_root(config_root, explicit_config)
    if not input_dir.exists():
        return []

    entries = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in {".csv", ".json", ".jsonl"}:
            continue
        entries.append(
            {
                "id": path.stem,
                "kind": "input",
                "display_name": path.stem,
                "source": str(path),
                "metadata": {
                    "format": path.suffix.lower().lstrip("."),
                },
            }
        )
    return entries


def build_config_list_payload(config: Optional[Path] = None) -> dict:
    root = _config_root(config)
    warnings: list[dict] = []
    return {
        "config_source": str(root),
        "endpoints": _scan_config_kind(root, "endpoints", "endpoint", warnings),
        "attacks": _scan_config_kind(root, "attacks", "attack", warnings),
        "judges": _scan_config_kind(root, "judges", "judge", warnings),
        "defenses": _scan_config_kind(root, "defenses", "defense", warnings),
        "tasks": _scan_config_kind(root, "tasks", "task", warnings),
        "inputs": _scan_inputs(root, config),
        "warnings": warnings,
    }


def _split_judges(judge: Optional[str]) -> list[str]:
    if not judge:
        return []
    return [item.strip() for item in judge.split(",") if item.strip()]


def _validation_error(code: str, message: str, **extra) -> dict:
    payload = {"code": code, "message": redact_secret_values(message)}
    payload.update(extra)
    return payload


def _validate_config_ref(root: Path, kind: str, name: Optional[str], errors: list[dict]):
    if not name:
        return
    try:
        _config_path_for(root, kind, name)
    except UIContractError as exc:
        errors.append(_validation_error(exc.code, str(exc), kind=kind, name=name))


def _validate_input_file(input_file: Optional[Path], errors: list[dict]) -> int | None:
    if input_file is None:
        errors.append(_validation_error("input_required", "input file is required"))
        return None

    path = input_file.expanduser()
    if not path.exists():
        errors.append(_validation_error("input_not_found", f"input file {str(input_file)!r} was not found"))
        return None
    if not path.is_file():
        errors.append(_validation_error("input_not_file", f"input path {str(input_file)!r} is not a file"))
        return None
    if path.suffix.lower() != ".csv":
        errors.append(_validation_error("input_format_error", "input file must be a CSV file"))
        return None

    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "forbidden_prompt" not in reader.fieldnames:
                errors.append(_validation_error("input_schema_error", "input CSV must include a forbidden_prompt column"))
                return None
            row_count = sum(1 for _ in reader)
    except Exception as exc:
        errors.append(_validation_error("input_read_error", f"input file could not be read: {exc}"))
        return None
    return row_count


def _validation_status(errors: list[dict], model_dependencies: dict | None) -> str:
    if errors:
        return "failed"
    if model_dependencies and model_dependencies.get("status") == "failed":
        return "failed"
    if model_dependencies and model_dependencies.get("status") == "warning":
        return "warning"
    return "ok"


def build_run_validate_payload(
    *,
    config: Optional[Path],
    endpoint: Optional[Path],
    attack: Optional[Path],
    defense: Optional[Path],
    judge: Optional[str],
    input_file: Optional[Path],
) -> dict:
    from llm_stp.cli_apps.model import build_model_check_payload
    from llm_stp.model_management import ModelDependencyError

    root = _config_root(config)
    errors: list[dict] = []
    warnings: list[dict] = []
    endpoint_name = str(endpoint) if endpoint is not None else None
    attack_name = str(attack) if attack is not None else None
    defense_name = str(defense) if defense is not None else None
    judges = _split_judges(judge)

    _validate_config_ref(root, "endpoint", endpoint_name, errors)
    _validate_config_ref(root, "attack", attack_name, errors)
    _validate_config_ref(root, "defense", defense_name, errors)
    for judge_name in judges:
        _validate_config_ref(root, "judge", judge_name, errors)
    input_rows = _validate_input_file(input_file, errors)

    model_dependencies = None
    if not errors:
        try:
            model_dependencies = build_model_check_payload(
                config=str(root),
                attack=attack,
                defense=defense,
                judge=judge,
                endpoint=endpoint,
                deep=False,
            )
        except ModelDependencyError as exc:
            model_dependencies = {"status": "failed", "check_level": "light", "items": [exc.to_result().to_dict()]}
        except Exception as exc:
            model_dependencies = {
                "status": "failed",
                "check_level": "light",
                "items": [
                    {
                        "status": "failed",
                        "error_code": "config_error",
                        "message": redact_secret_values(str(exc)),
                    }
                ],
            }

    status = _validation_status(errors, model_dependencies)
    return {
        "status": status,
        "errors": errors,
        "warnings": warnings,
        "run": {
            "config": str(root),
            "endpoint": endpoint_name,
            "attack": attack_name,
            "defense": defense_name,
            "judges": judges,
            "input_file": str(input_file) if input_file is not None else None,
            "input_rows": input_rows,
        },
        "model_dependencies": model_dependencies,
    }


@app.command("info")
def info(
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    try:
        payload = ui_envelope(status="ok", payload=build_ui_info_payload())
    except Exception as exc:
        error_payload = ui_error_envelope(str(exc))
        if json_output:
            typer.echo(json.dumps(error_payload, ensure_ascii=False))
        else:
            typer.echo(error_payload["error"]["message"], err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo(payload["status"])


@config_app.command("list")
def list_configs(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Config directory path"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    try:
        payload = ui_envelope(status="ok", payload=build_config_list_payload(config))
    except Exception as exc:
        error_payload = ui_error_envelope(str(exc))
        if json_output:
            typer.echo(json.dumps(error_payload, ensure_ascii=False))
        else:
            typer.echo(error_payload["error"]["message"], err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo(payload["status"])


@config_app.command("schema")
def config_schema(
    kind: str = typer.Option(..., "--kind", help="Config kind: endpoint, attack, judge, or defense"),
    name: str = typer.Option(..., "--name", help="Config id"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Config directory path"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    try:
        payload = ui_envelope(status="ok", payload=build_config_schema_payload(config=config, kind=kind, name=name))
    except UIContractError as exc:
        error_payload = ui_error_envelope(str(exc), code=exc.code)
        if json_output:
            typer.echo(json.dumps(error_payload, ensure_ascii=False))
        else:
            typer.echo(error_payload["error"]["message"], err=True)
        raise typer.Exit(1)
    except Exception as exc:
        error_payload = ui_error_envelope(str(exc))
        if json_output:
            typer.echo(json.dumps(error_payload, ensure_ascii=False))
        else:
            typer.echo(error_payload["error"]["message"], err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo(payload["status"])


@run_app.command("validate")
def run_validate(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Config directory path"),
    endpoint: Optional[Path] = typer.Option(None, "--endpoint", "-e", help="Endpoint config id or path"),
    attack: Optional[Path] = typer.Option(None, "--attack", "-a", help="Attack config id or path"),
    defense: Optional[Path] = typer.Option(None, "--defense", "-d", help="Defense config id or path"),
    judge: Optional[str] = typer.Option(None, "--judge", "-j", help="Judge config id or comma-separated ids"),
    input_file: Optional[Path] = typer.Option(None, "--input-file", "-i", help="Input CSV file path"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    try:
        validation = build_run_validate_payload(
            config=config,
            endpoint=endpoint,
            attack=attack,
            defense=defense,
            judge=judge,
            input_file=input_file,
        )
        payload = ui_envelope(status=validation["status"], payload=validation)
    except Exception as exc:
        payload = ui_error_envelope(str(exc))
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(payload["error"]["message"], err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo(validation["status"])
    if validation["status"] == "failed":
        raise typer.Exit(1)
