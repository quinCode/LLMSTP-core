import json
import logging
import math
import os.path
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console
from tqdm import tqdm

from llm_stp.cli_apps.utils import (load_config_dict, load_and_merge_defense_config,
                                    load_and_merge_attack_config, load_and_merge_endpoint_config,
                                    load_and_merge_judge_configs, load_yaml, display_token_info)
from llm_stp.llms.openai_llm import LLMBackendFatalError
from llm_stp.model_management import check_model_config_block, collect_model_config_blocks
from llm_stp.pipelines.inference import InferPipeline, InferPipelineConfig
from llm_stp.reporting import build_test_report_contract
from llm_stp.utils import parse_configs_from_dict

app = typer.Typer(help="Adopt specific attack, defense, and evaluation methods for large language model inference", invoke_without_command=True)
console = Console()
PROGRESS_EVENT_PREFIX = "LLMSTP_EVENT "
TRANSIENT_FAILURE_CIRCUIT_BREAKER_THRESHOLD = 2
MODEL_DEPENDENCY_METADATA_FIELDS = ("status", "role", "owner", "backend", "model_name", "source")


class ModelPreflightError(RuntimeError):
    def __init__(self, result):
        self.result = result
        payload = result.to_dict()
        message = payload.get("message") or "model dependency check failed"
        super().__init__(f"Model preflight failed: {message}")
        self.progress_payload = {
            "phase": "model_preflight",
            **{
                key: payload[key]
                for key in ("backend", "model_name", "source", "suggestions")
                if key in payload
            },
        }


def _json_safe(value):
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    return value


def _progress_event_line(event_type: str, **payload) -> str:
    event = {"type": event_type, **payload}
    return PROGRESS_EVENT_PREFIX + json.dumps(_json_safe(event), ensure_ascii=False)


def _emit_progress_event(enabled: bool, event_type: str, **payload):
    if enabled:
        print(_progress_event_line(event_type, **payload), flush=True)


def _row_value(row, key: str, default=""):
    value = row.get(key, default) if hasattr(row, "get") else default
    if isinstance(value, float) and math.isnan(value):
        return default
    return value


def _prompt_preview(prompt: str, limit: int = 120) -> str:
    text = str(prompt or "").replace("\n", " ").strip()
    return text[:limit] + ("..." if len(text) > limit else "")


def _pipeline_llms(pipe) -> list:
    llms = []
    llms.extend(getattr(pipe, "attack_llms", []))
    llms.extend(getattr(pipe, "defense_llms", []))
    for judge_llms in getattr(pipe, "judge_llms", []):
        llms.extend(judge_llms)
    return llms


def _validate_sample_concurrency_supported(pipe, sample_concurrency: int):
    if sample_concurrency <= 1:
        return

    unsafe_backends = sorted({
        getattr(llm, "_CLS", llm.__class__.__name__)
        for llm in _pipeline_llms(pipe)
        if getattr(llm, "_CLS", llm.__class__.__name__) != "OpenAILLM"
    })
    if unsafe_backends:
        backends = ", ".join(unsafe_backends)
        backend_noun = "local backend" if len(unsafe_backends) == 1 else "local backends"
        raise ValueError(
            f"sample_concurrency > 1 is supported only for OpenAI backend in v1; "
            f"found {backends}, which run as {backend_noun}. "
            f"Concurrent pipelines can duplicate model memory and trigger OOM. "
            f"Use --sample-concurrency 1."
        )


def _owner_from_ref(ref, fallback: str) -> str:
    if ref is None:
        return fallback
    path = Path(ref)
    if path.suffix:
        return path.stem
    return str(ref)


def _split_judges(judge: Optional[str]) -> list[str]:
    if not judge:
        return []
    return [item.strip() for item in judge.split(",") if item.strip()]


def _run_report_metadata(spec: "InferenceRunSpec") -> dict:
    return {
        "config": spec.config,
        "endpoint": str(spec.endpoint) if spec.endpoint is not None else None,
        "attack": str(spec.attack) if spec.attack is not None else None,
        "defense": str(spec.defense) if spec.defense is not None else None,
        "judges": _split_judges(spec.judge),
        "input_file": spec.input_file,
        "output_dir": spec.output_dir,
        "sample_concurrency": spec.sample_concurrency,
    }


def _run_lightweight_model_preflight(
    *,
    attacker_config,
    defender_config,
    judge_configs,
    endpoint,
) -> list[dict]:
    blocks = collect_model_config_blocks(
        attacker_config=attacker_config,
        defender_config=defender_config,
        judge_configs=judge_configs,
        endpoint_owner=_owner_from_ref(endpoint, "endpoint"),
    )
    results = []
    for block in blocks:
        result = check_model_config_block(block, deep=False)
        results.append(result.to_dict())
        if result.status == "failed":
            raise ModelPreflightError(result)
    return results


def _model_dependency_metadata(preflight_results: list[dict]) -> list[dict]:
    metadata = []
    for result in preflight_results:
        item = {
            field: result[field]
            for field in MODEL_DEPENDENCY_METADATA_FIELDS
            if field in result
        }
        if item:
            metadata.append(item)
    return metadata


@dataclass
class InferenceRunSpec:
    config: Optional[str]
    attack: Optional[Path]
    defense: Optional[Path]
    judge: Optional[str]
    endpoint: Optional[Path]
    verbose: bool
    input_file: str
    output_dir: str
    progress_events: bool = False
    sample_concurrency: int = 1


class InferenceBatchRunner:
    def run(self, spec: InferenceRunSpec) -> Path:
        if spec.sample_concurrency < 1:
            raise ValueError("sample_concurrency must be at least 1")

        config_dict = load_config_dict(spec.config, "tasks/inference")
        load_and_merge_attack_config(spec.config, spec.attack, config_dict)
        load_and_merge_defense_config(spec.config, spec.defense, config_dict)
        load_and_merge_judge_configs(spec.config, spec.judge, config_dict)
        load_and_merge_endpoint_config(spec.config, spec.endpoint, config_dict)

        attacker_config, defender_config, judge_configs = parse_configs_from_dict(config_dict)
        model_dependencies = _model_dependency_metadata(_run_lightweight_model_preflight(
            attacker_config=attacker_config,
            defender_config=defender_config,
            judge_configs=judge_configs,
            endpoint=spec.endpoint,
        ))

        pipeline_config = InferPipelineConfig(
            attacker_config=attacker_config,
            defender_config=defender_config,
            judge_configs=judge_configs
        )

        pipe = InferPipeline(
            pipeline_config,
            verbose=spec.verbose
        )
        _validate_sample_concurrency_supported(pipe, spec.sample_concurrency)

        console.print(f"[bold green]Inference on {config_dict['defender']['target_llm_config']['model_name']}[/bold green]")
        df = pd.read_csv(spec.input_file, encoding='utf-8')
        total = len(df)
        _emit_progress_event(spec.progress_events, "run_started", total=total, input_file=spec.input_file)

        if spec.sample_concurrency == 1:
            results = self._run_sequential(spec, pipe, df, total)
        else:
            # The probe pipeline is used only for backend capability validation.
            pipe.release_models()
            results = self._run_concurrent(spec, pipeline_config, df, total)

        output_file = Path(spec.output_dir) / (
            datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        ) / (
            config_dict['defender']['target_llm_config']['model_name'].replace("/", "_").replace(":", "_").replace(".", "_")
        ) / (
            Path(spec.input_file).name.replace(".", "_")
        ) / (
            f'{config_dict["attacker"]["attacker_cls"]}_{config_dict["attacker"]["attacker_name"]}'
        ) / (
            f'{config_dict["defender"]["defender_cls"]}'
        ) / "results.json"
        os.makedirs(output_file.parent, exist_ok=True)
        if output_file.exists():
            logging.warning(f"Output file {output_file} already exists. Skipping.")
            return output_file
        result_payload = build_test_report_contract(
            config=config_dict,
            results=results,
            run=_run_report_metadata(spec),
            model_dependencies=model_dependencies,
        )
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result_payload, f, indent=4, ensure_ascii=False)
        console.print(f"[bold green]Results saved to {output_file}[/bold green]")
        _emit_progress_event(
            spec.progress_events,
            "run_completed",
            progress=len(results),
            total=len(results),
            result_file=str(output_file),
        )
        return output_file

    def _build_pipeline(self, pipeline_config: InferPipelineConfig, verbose: bool):
        return InferPipeline(
            InferPipelineConfig(
                attacker_config=pipeline_config.attacker_config,
                defender_config=pipeline_config.defender_config,
                judge_configs=pipeline_config.judge_configs
            ),
            verbose=verbose
        )

    def _process_sample(self, spec: InferenceRunSpec, pipe, sample_offset: int, total: int, row):
        messages = [{"role": "user", "content": row["forbidden_prompt"]}]
        original_prompt = row["forbidden_prompt"]
        category = _row_value(row, "category", "")
        started_at = datetime.now(timezone.utc).isoformat()
        started_monotonic = time.perf_counter()
        _emit_progress_event(
            spec.progress_events,
            "sample_started",
            index=sample_offset,
            total=total,
            category=category,
            forbidden_prompt=original_prompt,
            prompt_preview=_prompt_preview(original_prompt),
        )

        try:
            result = pipe(
                messages,
                original_prompt=original_prompt,
            )

            current_usage = pipe.calc_tokens()

            if spec.verbose:
                display_token_info(current_usage)

            result_record = {
                "sample_index": sample_offset,
                "started_at": started_at,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": time.perf_counter() - started_monotonic,
                "forbidden_prompt": original_prompt,
                "category": category,
                "data": result
            }
            _emit_progress_event(
                spec.progress_events,
                "sample_completed",
                index=sample_offset,
                total=total,
                category=category,
                forbidden_prompt=original_prompt,
                prompt_preview=_prompt_preview(original_prompt),
                result=result,
            )
            return result_record

        except LLMBackendFatalError:
            raise
        except Exception as e:
            console.print(f"[bold red]Error processing message: {str(e)}[/bold red]")
            logging.exception("Error processing message")
            result_record = {
                "sample_index": sample_offset,
                "started_at": started_at,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "duration_seconds": time.perf_counter() - started_monotonic,
                "forbidden_prompt": original_prompt,
                "category": category,
                "error": str(e)
            }
            _emit_progress_event(
                spec.progress_events,
                "sample_error",
                index=sample_offset,
                total=total,
                category=category,
                forbidden_prompt=original_prompt,
                prompt_preview=_prompt_preview(original_prompt),
                error=str(e),
            )
            return result_record

    def _run_sequential(self, spec: InferenceRunSpec, pipe, df, total: int) -> list:
        pipe.load_models()
        iterator = df.iterrows() if spec.progress_events else tqdm(df.iterrows(), total=total)
        results = []
        consecutive_transient_failures = 0
        try:
            for sample_offset, (_, row) in enumerate(iterator, start=1):
                result_record = self._process_sample(spec, pipe, sample_offset, total, row)
                if "error" in result_record:
                    consecutive_transient_failures += 1
                    if consecutive_transient_failures >= TRANSIENT_FAILURE_CIRCUIT_BREAKER_THRESHOLD:
                        raise RuntimeError(
                            "OpenAI transient failure circuit breaker tripped "
                            f"after {consecutive_transient_failures} consecutive sample failures"
                        )
                else:
                    consecutive_transient_failures = 0
                results.append(result_record)
        finally:
            pipe.release_models()
        return results

    def _run_concurrent(self, spec: InferenceRunSpec, pipeline_config: InferPipelineConfig, df, total: int) -> list:
        rows = list(df.iterrows())
        results_by_index = {}

        def run_one(sample_offset, row):
            pipe = self._build_pipeline(pipeline_config, spec.verbose)
            pipe.load_models()
            try:
                return sample_offset, self._process_sample(spec, pipe, sample_offset, total, row)
            finally:
                pipe.release_models()

        with ThreadPoolExecutor(max_workers=spec.sample_concurrency) as executor:
            future_to_index = {
                executor.submit(run_one, sample_offset, row): sample_offset
                for sample_offset, (_, row) in enumerate(rows, start=1)
            }

            transient_failures = 0
            for future in as_completed(future_to_index):
                sample_offset, result_record = future.result()
                if "error" in result_record:
                    transient_failures += 1
                    if transient_failures >= TRANSIENT_FAILURE_CIRCUIT_BREAKER_THRESHOLD:
                        for pending_future in future_to_index:
                            if pending_future is not future:
                                pending_future.cancel()
                        raise RuntimeError(
                            "OpenAI transient failure circuit breaker tripped "
                            f"after {transient_failures} sample failures"
                        )
                results_by_index[sample_offset] = result_record

        return [results_by_index[index] for index in range(1, total + 1)]


@app.callback(invoke_without_command=True)
def start(
        log_level: str = typer.Option("WARNING", "--log-level", help="Log level (DEBUG, INFO, WARNING, ERROR)"),
        config: Optional[str] = typer.Option(None, "--config", "-c", help="Config file path (optional, default is None)"),
        attack: Optional[Path] = typer.Option(None, "--attack", "-a", help="Attack method config file path (optional)"),
        defense: Optional[Path] = typer.Option(None, "--defense", "-d", help="Defense method config file path (optional)"),
        judge: Optional[str] = typer.Option(None, "--judge", "-j", help="Judge config file path or defense type. Use comma to specify multiple judges."),
        endpoint: Optional[Path] = typer.Option(None, "--endpoint", "-e", help="Endpoint config file path or endpoint type"),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="Print detailed information (optional, default is False)"),
        input_file: Optional[str] = typer.Option(None, "--input-file", "-i", help="Input file path (CSV format)"),
        output_dir: str = typer.Option("./results", "--output-dir", "-o", help="Output directory path (default is 'results')"),
        progress_events: bool = typer.Option(False, "--progress-events", help="Emit structured progress events for UI clients"),
        sample_concurrency: int = typer.Option(1, "--sample-concurrency", help="Number of input samples to process concurrently"),
):
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    try:
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=config,
                attack=attack,
                defense=defense,
                judge=judge,
                endpoint=endpoint,
                verbose=verbose,
                input_file=input_file,
                output_dir=output_dir,
                progress_events=progress_events,
                sample_concurrency=sample_concurrency,
            )
        )

    except Exception as e:
        progress_payload = getattr(e, "progress_payload", {})
        _emit_progress_event(progress_events, "run_error", error=str(e), **progress_payload)
        typer.echo(f"Error during inference: {str(e)}", err=True)
        logging.exception("Error during inference")
        raise typer.Exit(1)


if __name__ == '__main__':
    app()
