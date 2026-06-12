import json
from pathlib import Path
from typing import Optional

import typer

from llm_stp.cli_apps.utils import (
    load_and_merge_attack_config,
    load_and_merge_defense_config,
    load_and_merge_endpoint_config,
    load_and_merge_judge_configs,
    load_config_dict,
)
from llm_stp.model_management import (
    ModelConfigError,
    ModelDependencyError,
    check_model_config_block,
    collect_model_config_blocks,
    prepare_model_config_block,
)
from llm_stp.model_management.adapters.ollama import OllamaDependencyAdapter
from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.discovery import list_huggingface_inventory, list_llamacpp_inventory, model_catalog
from llm_stp.utils import parse_configs_from_dict


app = typer.Typer(help="Check and prepare model dependencies")
PROGRESS_EVENT_PREFIX = "LLMSTP_EVENT "


def _owner_from_ref(ref, fallback: str) -> str:
    if ref is None:
        return fallback
    path = Path(ref)
    if path.suffix:
        return path.stem
    return str(ref)


def _status_from_items(items: list[dict]) -> str:
    if any(item.get("status") == "failed" for item in items):
        return "failed"
    if any(item.get("status") == "warning" for item in items):
        return "warning"
    return "ok"


def _progress_event_line(event_type: str, **payload) -> str:
    return PROGRESS_EVENT_PREFIX + json.dumps({"type": event_type, **payload}, ensure_ascii=False)


def _emit_progress_event(enabled: bool, event_type: str, **payload):
    if enabled:
        print(_progress_event_line(event_type, **payload), flush=True)


def _collect_run_model_blocks(
    *,
    config: Optional[str],
    attack: Optional[Path],
    defense: Optional[Path],
    judge: Optional[str],
    endpoint: Optional[Path],
) -> list[ModelConfigBlock]:
    config_dict = load_config_dict(config, "tasks/inference")
    load_and_merge_attack_config(config, attack, config_dict)
    load_and_merge_defense_config(config, defense, config_dict)
    load_and_merge_judge_configs(config, judge, config_dict)
    load_and_merge_endpoint_config(config, endpoint, config_dict)

    attacker_config, defender_config, judge_configs = parse_configs_from_dict(config_dict)
    blocks = collect_model_config_blocks(
        attacker_config=attacker_config,
        defender_config=defender_config,
        judge_configs=judge_configs,
        endpoint_owner=_owner_from_ref(endpoint, "endpoint"),
    )
    return blocks


def build_model_check_payload(
    *,
    config: Optional[str],
    attack: Optional[Path],
    defense: Optional[Path],
    judge: Optional[str],
    endpoint: Optional[Path],
    deep: bool = False,
) -> dict:
    blocks = _collect_run_model_blocks(
        config=config,
        attack=attack,
        defense=defense,
        judge=judge,
        endpoint=endpoint,
    )
    items = [check_model_config_block(block, deep=deep).to_dict() for block in blocks]
    return {"status": _status_from_items(items), "check_level": "deep" if deep else "light", "items": items}


def _prepare_item_from_results(block: ModelConfigBlock, check_payload: dict) -> dict:
    if check_payload.get("status") == "failed":
        item = dict(check_payload)
        item["phase"] = "check"
        item["prepare_status"] = "blocked"
        return item

    prepare_payload = prepare_model_config_block(block).to_dict()
    if prepare_payload.get("error_code") == "not_required":
        item = dict(check_payload)
        item["prepare_status"] = "not_required"
        item["message"] = prepare_payload["message"]
        return item

    item = dict(prepare_payload)
    item["phase"] = "prepare"
    item["prepare_status"] = "completed" if item.get("status") == "ok" else "failed"
    return item


def build_model_prepare_payload(
    *,
    config: Optional[str],
    attack: Optional[Path],
    defense: Optional[Path],
    judge: Optional[str],
    endpoint: Optional[Path],
    progress_events: bool = False,
) -> dict:
    blocks = _collect_run_model_blocks(
        config=config,
        attack=attack,
        defense=defense,
        judge=judge,
        endpoint=endpoint,
    )
    _emit_progress_event(progress_events, "model_prepare_started", total=len(blocks))

    items = []
    for index, block in enumerate(blocks, start=1):
        _emit_progress_event(
            progress_events,
            "model_prepare_item_started",
            index=index,
            total=len(blocks),
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source=block.prepare_config.artifact_source,
        )
        check_payload = check_model_config_block(block, deep=False).to_dict()
        item = _prepare_item_from_results(block, check_payload)
        items.append(item)
        event_type = "model_prepare_item_failed" if item.get("status") == "failed" else "model_prepare_item_completed"
        _emit_progress_event(progress_events, event_type, index=index, total=len(blocks), item=item)

    payload = {"status": _status_from_items(items), "items": items}
    _emit_progress_event(progress_events, "model_prepare_completed", status=payload["status"], total=len(blocks))
    return payload


@app.command("check")
def check(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config directory path"),
    attack: Optional[Path] = typer.Option(None, "--attack", "-a", help="Attack config path or preset"),
    defense: Optional[Path] = typer.Option(None, "--defense", "-d", help="Defense config path or preset"),
    judge: Optional[str] = typer.Option(None, "--judge", "-j", help="Judge config path or preset list"),
    endpoint: Optional[Path] = typer.Option(None, "--endpoint", "-e", help="Endpoint config path or preset"),
    deep: bool = typer.Option(False, "--deep", help="Perform explicit deep dependency checks"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    try:
        payload = build_model_check_payload(
            config=config,
            attack=attack,
            defense=defense,
            judge=judge,
            endpoint=endpoint,
            deep=deep,
        )
    except ModelDependencyError as exc:
        payload = {"status": "failed", "check_level": "deep" if deep else "light", "items": [exc.to_result().to_dict()]}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(exc.redacted_message(), err=True)
        raise typer.Exit(1)
    except Exception as exc:
        config_error = ModelConfigError(str(exc))
        payload = {
            "status": "failed",
            "check_level": "deep" if deep else "light",
            "items": [config_error.to_result().to_dict()],
        }
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(config_error.redacted_message(), err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo(payload["status"])
    if payload["status"] == "failed":
        raise typer.Exit(1)


@app.command("prepare")
def prepare(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config directory path"),
    attack: Optional[Path] = typer.Option(None, "--attack", "-a", help="Attack config path or preset"),
    defense: Optional[Path] = typer.Option(None, "--defense", "-d", help="Defense config path or preset"),
    judge: Optional[str] = typer.Option(None, "--judge", "-j", help="Judge config path or preset list"),
    endpoint: Optional[Path] = typer.Option(None, "--endpoint", "-e", help="Endpoint config path or preset"),
    progress_events: bool = typer.Option(False, "--progress-events", help="Emit structured model prepare events"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    try:
        payload = build_model_prepare_payload(
            config=config,
            attack=attack,
            defense=defense,
            judge=judge,
            endpoint=endpoint,
            progress_events=progress_events,
        )
    except ModelDependencyError as exc:
        payload = {"status": "failed", "items": [exc.to_result().to_dict()]}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(exc.redacted_message(), err=True)
        raise typer.Exit(1)
    except Exception as exc:
        config_error = ModelConfigError(str(exc))
        payload = {"status": "failed", "items": [config_error.to_result().to_dict()]}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(config_error.redacted_message(), err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        typer.echo(payload["status"])
    if payload["status"] == "failed":
        raise typer.Exit(1)


@app.command("list")
def list_models(
    backend: str = typer.Option(..., "--backend", help="Backend inventory to list"),
    path: Optional[Path] = typer.Option(None, "--path", help="Local inventory path"),
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    backend_name = backend.strip().lower()
    if backend_name == "huggingface":
        payload = {"backend": "huggingface", "models": list_huggingface_inventory(path or "./models")}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            for model in payload["models"]:
                typer.echo(model.get("model_name", ""))
        return

    if backend_name == "llamacpp":
        if path is None:
            payload = {"backend": "llamacpp", "status": "failed", "error": "--path is required for llamacpp inventory"}
            if json_output:
                typer.echo(json.dumps(payload, ensure_ascii=False))
            else:
                typer.echo(payload["error"], err=True)
            raise typer.Exit(1)
        payload = {"backend": "llamacpp", "models": list_llamacpp_inventory(path)}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            for model in payload["models"]:
                typer.echo(model.get("file_name", ""))
        return

    if backend_name != "ollama":
        payload = {"backend": backend_name, "status": "failed", "error": "unsupported backend"}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(payload["error"], err=True)
        raise typer.Exit(1)

    try:
        payload = {"backend": "ollama", "models": OllamaDependencyAdapter().list_installed()}
    except Exception as exc:
        payload = {"backend": "ollama", "status": "failed", "error": f"Ollama daemon is not reachable: {exc}"}
        if json_output:
            typer.echo(json.dumps(payload, ensure_ascii=False))
        else:
            typer.echo(payload["error"], err=True)
        raise typer.Exit(1)

    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        for model in payload["models"]:
            typer.echo(model.get("name", ""))


@app.command("catalog")
def catalog(
    json_output: bool = typer.Option(False, "--json", help="Emit structured JSON output"),
):
    payload = {"status": "ok", "items": model_catalog()}
    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        for item in payload["items"]:
            typer.echo(item.get("model_name", ""))
