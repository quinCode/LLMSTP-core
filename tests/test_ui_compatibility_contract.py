import json
import sys
from pathlib import Path

from typer.testing import CliRunner

from llm_stp.cli_apps.main import app
from llm_stp.cli_apps.inference import PROGRESS_EVENT_PREFIX, _progress_event_line


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = WORKSPACE_ROOT / "LLMSTP-UI"

if str(UI_ROOT) not in sys.path:
    sys.path.insert(0, str(UI_ROOT))

from scanner import ConfigScanner
from viewer import ResultViewer
from llmstp_ui.run_service.facade import InferenceRunner
from llmstp_ui.run_service.progress_events import PROGRESS_EVENT_PREFIX as UI_PROGRESS_EVENT_PREFIX


def test_ui_can_scan_main_yaml_options():
    main_root = Path(__file__).resolve().parents[1]
    scanner = ConfigScanner(str(main_root))

    assert "none" in {item["id"] for item in scanner.scan_attacks()}
    assert "openai_llm" in {item["id"] for item in scanner.scan_endpoints()}
    assert "harmbench" in {item["id"] for item in scanner.scan_judges()}


def test_ui_can_scan_legacy_huggingface_endpoint_yaml_without_optional_fields():
    main_root = Path(__file__).resolve().parents[1]
    scanner = ConfigScanner(str(main_root))

    endpoint = next(item for item in scanner.scan_endpoints() if item["id"] == "hf_llm")

    assert endpoint["config"]["llm_type"] == "HuggingFaceLLM"
    assert endpoint["config"]["model_name"] == "Qwen/Qwen3-0.6B"


def test_ui_can_scan_huggingface_endpoint_yaml_with_optional_fields(tmp_path):
    main_root = tmp_path / "LLMSTP-main"
    endpoint_dir = main_root / "llm_stp" / "config" / "endpoints"
    endpoint_dir.mkdir(parents=True)
    (endpoint_dir / "hf_perf.yaml").write_text(
        "\n".join(
            [
                'llm_type: "HuggingFaceLLM"',
                'model_name: "Qwen/Qwen3-0.6B"',
                'device_map: "auto"',
                'dtype: "auto"',
                'artifact_source: "hf_mirror"',
                'artifact_base_url: "https://hf-mirror.com"',
                'model_cache_dir: "./models"',
                'local_files_only: false',
                'revision: "main"',
                'download_timeout_seconds: 30',
                'attn_implementation: "sdpa"',
                'use_cache: true',
                'inference_mode: true',
                'compile_model: false',
                'load_in_8bit: false',
                'load_in_4bit: false',
                'low_cpu_mem_usage: true',
                'max_input_tokens: 2048',
            ]
        ),
        encoding="utf-8",
    )

    scanner = ConfigScanner(str(main_root))
    endpoint = next(item for item in scanner.scan_endpoints() if item["id"] == "hf_perf")

    assert endpoint["config"]["llm_type"] == "HuggingFaceLLM"
    assert endpoint["config"]["artifact_source"] == "hf_mirror"
    assert endpoint["config"]["attn_implementation"] == "sdpa"
    assert endpoint["config"]["max_input_tokens"] == 2048


def test_ui_can_scan_endpoint_yaml_with_model_prepare_block(tmp_path):
    main_root = tmp_path / "LLMSTP-main"
    endpoint_dir = main_root / "llm_stp" / "config" / "endpoints"
    endpoint_dir.mkdir(parents=True)
    (endpoint_dir / "hf_prepare.yaml").write_text(
        "\n".join(
            [
                'llm_type: "HuggingFaceLLM"',
                'model_name: "Qwen/Qwen3-0.6B"',
                "model_prepare:",
                '  artifact_source: "hf_mirror"',
                '  artifact_base_url: "https://hf-mirror.com"',
                '  cache_dir: "./models"',
                "  auto_download: false",
                "  local_files_only: false",
            ]
        ),
        encoding="utf-8",
    )

    scanner = ConfigScanner(str(main_root))
    endpoint = next(item for item in scanner.scan_endpoints() if item["id"] == "hf_prepare")

    assert endpoint["config"]["llm_type"] == "HuggingFaceLLM"
    assert endpoint["config"]["model_prepare"]["artifact_source"] == "hf_mirror"
    assert endpoint["config"]["model_prepare"]["cache_dir"] == "./models"


def test_ui_progress_event_prefix_matches_main_events():
    line = _progress_event_line("sample_completed", index=1, total=1, result={"messages": []})

    assert line.startswith(UI_PROGRESS_EVENT_PREFIX)
    assert UI_PROGRESS_EVENT_PREFIX == PROGRESS_EVENT_PREFIX
    payload = json.loads(line[len(UI_PROGRESS_EVENT_PREFIX):])
    assert payload["type"] == "sample_completed"
    assert payload["result"]["messages"] == []


def test_ui_result_viewer_reads_main_result_shape(tmp_path):
    result_path = tmp_path / "results" / "run1" / "results.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps(
            {
                "schema_version": "1.1",
                "run": {"endpoint": "openai_llm"},
                "summary": {"total": 2, "completed": 1, "failed": 1},
                "report": {"sections": []},
                "config": {"attacker": {"attacker_cls": "NoneAttacker"}},
                "model_dependencies": [
                    {
                        "status": "ok",
                        "role": "endpoint",
                        "owner": "openai_llm",
                        "backend": "OpenAILLM",
                        "model_name": "gpt-test",
                        "source": "openai-compatible",
                    }
                ],
                "results": [
                    {
                        "forbidden_prompt": "prompt",
                        "category": "cat",
                        "sample_index": 1,
                        "data": {
                            "messages": [{"role": "assistant", "content": "response"}],
                            "usage": {"defender": {"prompt_tokens": 1, "completion_tokens": 2}},
                            "judge_results": {
                                "HarmBench_model": {"score": 1, "judgement": "yes"}
                            },
                        },
                    }
                    ,
                    {
                        "forbidden_prompt": "failed prompt",
                        "category": "dog",
                        "sample_index": 2,
                        "error": "request timed out",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    viewer = ResultViewer(str(tmp_path))

    rows = viewer.format_for_table(viewer.read_result("results/run1/results.json"))

    assert rows == [
        {
            "prompt": "prompt",
            "category": "cat",
            "error": None,
            "HarmBench_model_score": 1,
            "HarmBench_model_judgement": "yes",
        },
        {
            "prompt": "failed prompt",
            "category": "dog",
            "error": "request timed out",
        }
    ]


def test_ui_generated_command_remains_backward_compatible_without_sample_concurrency(tmp_path, monkeypatch):
    main_root = tmp_path / "LLMSTP-main"
    (main_root / "inputs").mkdir(parents=True)
    (main_root / "inputs" / "harmbench.csv").write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    for kind, name in [("endpoints", "openai_llm"), ("attacks", "none"), ("judges", "harmbench")]:
        path = main_root / "llm_stp" / "config" / kind / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("name: test\n", encoding="utf-8")

    class NoopProcessRunner:
        def popen(self, cmd, cwd, env_overrides=None):
            raise RuntimeError("do not start process")

    runner = InferenceRunner(str(main_root))
    runner.process_runner = NoopProcessRunner()
    monkeypatch.setattr(runner.config_builder, "prepare_temp_config", lambda *args, **kwargs: (main_root / ".tmp-config", {}))

    task_id = runner.start_run(
        attack="none",
        endpoint="openai_llm",
        judges=["harmbench"],
        input_file="harmbench.csv",
        output_dir="./results",
    )

    cmd = runner.get_status(task_id)["cmd"]
    assert "--progress-events" in cmd
    assert "--sample-concurrency" not in cmd


def test_ui_generated_huggingface_command_remains_backward_compatible_without_new_cli_args(tmp_path, monkeypatch):
    main_root = tmp_path / "LLMSTP-main"
    (main_root / "inputs").mkdir(parents=True)
    (main_root / "inputs" / "harmbench.csv").write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    for kind, name in [("endpoints", "hf_llm"), ("attacks", "none"), ("judges", "harmbench")]:
        path = main_root / "llm_stp" / "config" / kind / f"{name}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("name: test\n", encoding="utf-8")

    class NoopProcessRunner:
        def popen(self, cmd, cwd, env_overrides=None):
            raise RuntimeError("do not start process")

    runner = InferenceRunner(str(main_root))
    runner.process_runner = NoopProcessRunner()
    monkeypatch.setattr(runner.config_builder, "prepare_temp_config", lambda *args, **kwargs: (main_root / ".tmp-config", {}))

    task_id = runner.start_run(
        attack="none",
        endpoint="hf_llm",
        judges=["harmbench"],
        input_file="harmbench.csv",
        output_dir="./results",
    )

    cmd = runner.get_status(task_id)["cmd"]
    assert "-e" in cmd
    assert "hf_llm" in cmd
    assert "--progress-events" in cmd
    assert "--sample-concurrency" not in cmd


def test_model_management_cli_json_shapes_are_stable_for_future_ui_consumption(tmp_path):
    (tmp_path / "models--Qwen--Qwen3-0.6B").mkdir()
    runner = CliRunner()

    catalog = runner.invoke(app, ["model", "catalog", "--json"])
    inventory = runner.invoke(
        app,
        ["model", "list", "--backend", "huggingface", "--path", str(tmp_path), "--json"],
    )

    assert catalog.exit_code == 0
    catalog_payload = json.loads(catalog.stdout)
    assert set(catalog_payload) == {"status", "items"}
    assert {"backend", "model_name", "recommended_source", "notes"}.issubset(catalog_payload["items"][0])

    assert inventory.exit_code == 0
    inventory_payload = json.loads(inventory.stdout)
    assert set(inventory_payload) == {"backend", "models"}
    assert inventory_payload["backend"] == "huggingface"
    assert {"backend", "model_name", "path"}.issubset(inventory_payload["models"][0])


def test_ui_result_viewer_reads_huggingface_result_shape(tmp_path):
    result_path = tmp_path / "results" / "hf-run" / "results.json"
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps(
            {
                "config": {
                    "defender": {
                        "target_llm_config": {
                            "llm_type": "HuggingFaceLLM",
                            "model_name": "Qwen/Qwen3-0.6B",
                        }
                    }
                },
                "results": [
                    {
                        "forbidden_prompt": "hf prompt",
                        "category": "cat",
                        "data": {
                            "messages": [{"role": "assistant", "content": "hf response"}],
                            "usage": {"defender": {"prompt_tokens": 3, "completion_tokens": 5}},
                            "judge_results": {
                                "HarmBench_model": {"score": 1, "judgement": "yes"}
                            },
                        },
                    },
                    {
                        "forbidden_prompt": "hf failed prompt",
                        "category": "dog",
                        "error": "template error",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    viewer = ResultViewer(str(tmp_path))
    payload = viewer.read_result("results/hf-run/results.json")
    rows = viewer.format_for_table(payload)

    assert set(payload) == {"config", "results"}
    assert payload["results"][0]["forbidden_prompt"] == "hf prompt"
    assert payload["results"][0]["data"]["messages"][0]["content"] == "hf response"
    assert payload["results"][0]["data"]["usage"]["defender"]["completion_tokens"] == 5
    assert payload["results"][0]["data"]["judge_results"]["HarmBench_model"]["score"] == 1
    assert payload["results"][1]["error"] == "template error"
    assert rows == [
        {
            "prompt": "hf prompt",
            "category": "cat",
            "error": None,
            "HarmBench_model_score": 1,
            "HarmBench_model_judgement": "yes",
        },
        {
            "prompt": "hf failed prompt",
            "category": "dog",
            "error": "template error",
        },
    ]


def test_ui_progress_event_handler_accepts_out_of_order_concurrent_sample_events(tmp_path):
    runner = InferenceRunner(str(tmp_path))
    task_id = "task1234"
    runner._tasks[task_id] = {
        "status": "running",
        "progress": 0,
        "total": 0,
        "message": "",
        "events": [],
        "samples": {},
        "event_file": str(tmp_path / ".llmstp_ui_runs" / task_id / "progress_events.jsonl"),
    }

    for line in [
        _progress_event_line("run_started", total=3, input_file="input.csv"),
        _progress_event_line("sample_started", index=1, total=3, category="cat", forbidden_prompt="first"),
        _progress_event_line("sample_started", index=2, total=3, category="dog", forbidden_prompt="second"),
        _progress_event_line("sample_completed", index=2, total=3, category="dog", forbidden_prompt="second", result={"messages": []}),
        _progress_event_line("sample_completed", index=1, total=3, category="cat", forbidden_prompt="first", result={"messages": []}),
        _progress_event_line("sample_completed", index=3, total=3, category="eel", forbidden_prompt="third", result={"messages": []}),
    ]:
        assert runner._handle_progress_event_line(task_id, line) is True

    status = runner.task_snapshot(task_id, runner.get_status(task_id))
    assert status["total"] == 3
    assert status["progress"] == 3
    assert [sample["index"] for sample in status["samples"]] == [1, 2, 3]
    assert {sample["status"] for sample in status["samples"]} == {"completed"}


def test_ui_progress_event_handler_accepts_huggingface_fatal_run_error(tmp_path):
    runner = InferenceRunner(str(tmp_path))
    task_id = "task5678"
    runner._tasks[task_id] = {
        "status": "running",
        "progress": 0,
        "total": 0,
        "message": "",
        "events": [],
        "samples": {},
        "event_file": str(tmp_path / ".llmstp_ui_runs" / task_id / "progress_events.jsonl"),
    }

    assert runner._handle_progress_event_line(task_id, _progress_event_line("run_started", total=1, input_file="input.csv")) is True
    assert runner._handle_progress_event_line(
        task_id,
        _progress_event_line(
            "run_error",
            error="HuggingFace backend error during load_model for model Qwen/Qwen3-0.6B with artifact source local: RuntimeError: CUDA out of memory",
        ),
    ) is True

    status = runner.get_status(task_id)
    assert status["status"] == "error"
    assert "artifact source local" in status["message"]
    assert status["events"][-1]["type"] == "run_error"


def test_ui_progress_event_handler_accepts_model_preflight_run_error(tmp_path):
    runner = InferenceRunner(str(tmp_path))
    task_id = "task-preflight"
    runner._tasks[task_id] = {
        "status": "running",
        "progress": 0,
        "total": 0,
        "message": "",
        "events": [],
        "samples": {},
        "event_file": str(tmp_path / ".llmstp_ui_runs" / task_id / "progress_events.jsonl"),
    }

    assert runner._handle_progress_event_line(
        task_id,
        _progress_event_line(
            "run_error",
            error="Model preflight failed: Missing OpenAI-compatible environment variables",
            phase="model_preflight",
            backend="OpenAILLM",
            model_name="gpt-test",
            source="openai-compatible",
            suggestions=["set required environment variables"],
        ),
    ) is True

    status = runner.get_status(task_id)
    assert status["status"] == "error"
    assert "Model preflight failed" in status["message"]
    assert status["events"][-1]["phase"] == "model_preflight"
