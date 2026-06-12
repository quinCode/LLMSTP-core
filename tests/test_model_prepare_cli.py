import json

from typer.testing import CliRunner

from llm_stp.cli_apps.inference import PROGRESS_EVENT_PREFIX
from llm_stp.cli_apps.main import app
from llm_stp.model_management.adapters.ollama import OllamaDependencyAdapter


def _write_minimal_run_config(config_dir):
    (config_dir / "tasks").mkdir(parents=True)
    (config_dir / "attacks").mkdir()
    (config_dir / "endpoints").mkdir()
    (config_dir / "judges").mkdir()
    (config_dir / "tasks" / "inference.yaml").write_text(
        "\n".join(
            [
                "attacker:",
                "  attacker_cls: NoneAttacker",
                "  attacker_name: none",
                "defender:",
                "  defender_cls: NoneDefender",
                "  defender_name: none",
                "  target_llm_config: {}",
                "judges: []",
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "attacks" / "none.yaml").write_text(
        "attacker_cls: NoneAttacker\nattacker_name: none\n",
        encoding="utf-8",
    )
    (config_dir / "endpoints" / "openai_llm.yaml").write_text(
        "\n".join(
            [
                'llm_type: "OpenAILLM"',
                'model_name: "target-model"',
                'env_prefix: "TARGET"',
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "judges" / "harmbench.yaml").write_text(
        "\n".join(
            [
                "judge_cls: HarmBenchJudge",
                "judge_name: harmbench",
                "judge_llm_config:",
                '  llm_type: "OpenAILLM"',
                '  model_name: "judge-model"',
                '  env_prefix: "JUDGE"',
                "judge_llm_gen_config:",
                "  max_tokens: 8",
            ]
        ),
        encoding="utf-8",
    )


def test_model_prepare_json_reports_satisfied_dependencies_without_side_effects(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    monkeypatch.setenv("TARGET_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TARGET_OPENAI_API_KEY", "sk-target")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")
    files_before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "prepare",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert [
        (item["role"], item["owner"], item["model_name"], item["prepare_status"], item["message"])
        for item in payload["items"]
    ] == [
        ("endpoint", "openai_llm", "target-model", "not_required", "model dependencies are already satisfied"),
        ("judge", "harmbench.judge_llm_config", "judge-model", "not_required", "model dependencies are already satisfied"),
    ]
    files_after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    assert files_after == files_before


def test_model_prepare_progress_events_report_stage_lifecycle(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    monkeypatch.setenv("TARGET_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TARGET_OPENAI_API_KEY", "sk-target")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "prepare",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "--progress-events",
            "--json",
        ],
    )

    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    events = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])
        for line in lines
        if line.startswith(PROGRESS_EVENT_PREFIX)
    ]
    assert [event["type"] for event in events] == [
        "model_prepare_started",
        "model_prepare_item_started",
        "model_prepare_item_completed",
        "model_prepare_item_started",
        "model_prepare_item_completed",
        "model_prepare_completed",
    ]
    assert events[0]["total"] == 2
    assert events[-1]["status"] == "ok"
    assert all(not event["type"].startswith("sample_") for event in events)

    json_lines = [line for line in lines if not line.startswith(PROGRESS_EVENT_PREFIX)]
    assert json.loads(json_lines[-1])["status"] == "ok"


def test_model_prepare_reports_check_only_failure_without_prepare_attempt(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    monkeypatch.delenv("TARGET_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("TARGET_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "prepare",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "--progress-events",
            "--json",
        ],
    )

    assert result.exit_code == 1
    lines = result.stdout.splitlines()
    events = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])
        for line in lines
        if line.startswith(PROGRESS_EVENT_PREFIX)
    ]
    assert "model_prepare_item_failed" in [event["type"] for event in events]
    assert events[-1]["type"] == "model_prepare_completed"
    assert events[-1]["status"] == "failed"

    payload = json.loads([line for line in lines if not line.startswith(PROGRESS_EVENT_PREFIX)][-1])
    assert payload["status"] == "failed"
    assert payload["items"][0]["phase"] == "check"
    assert payload["items"][0]["error_code"] == "credential_error"
    assert "TARGET_OPENAI_BASE_URL" in payload["items"][0]["message"]


def test_model_prepare_pulls_missing_ollama_model_when_prepare_is_explicit(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    (tmp_path / "endpoints" / "openai_llm.yaml").write_text(
        "\n".join(
            [
                'llm_type: "OllamaLLM"',
                'model_name: "dolphin3:8b"',
                "model_prepare:",
                "  auto_download: true",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")

    def fake_list_models(self):
        return {"models": [{"name": "qwen2:7b"}]}

    pulled = []

    def fake_pull_model(self, model_name):
        pulled.append(model_name)

    monkeypatch.setattr(OllamaDependencyAdapter, "_call_list_models", fake_list_models)
    from llm_stp.model_management.prepare import OllamaPrepareAdapter

    monkeypatch.setattr(OllamaPrepareAdapter, "_pull_model", fake_pull_model)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "prepare",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "--progress-events",
            "--json",
        ],
    )

    assert result.exit_code == 0
    lines = result.stdout.splitlines()
    events = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])
        for line in lines
        if line.startswith(PROGRESS_EVENT_PREFIX)
    ]
    completed_events = [event for event in events if event["type"] == "model_prepare_item_completed"]
    assert completed_events[0]["item"]["phase"] == "prepare"

    payload = json.loads([line for line in lines if not line.startswith(PROGRESS_EVENT_PREFIX)][-1])
    assert payload["status"] == "ok"
    assert payload["items"][0]["phase"] == "prepare"
    assert payload["items"][0]["prepare_status"] == "completed"
    assert payload["items"][0]["source"] == "ollama"
    assert pulled == ["dolphin3:8b"]


def test_model_prepare_downloads_huggingface_artifact_with_configured_source(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    (tmp_path / "endpoints" / "openai_llm.yaml").write_text(
        "\n".join(
            [
                'llm_type: "HuggingFaceLLM"',
                'model_name: "Qwen/Qwen3-0.6B"',
                "model_prepare:",
                '  artifact_source: "hf_mirror"',
                '  artifact_base_url: "https://hf-mirror.example"',
                f'  cache_dir: "{(tmp_path / "cache").as_posix()}"',
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")

    calls = []

    def fake_snapshot_download(self, **kwargs):
        calls.append(kwargs)
        return str(tmp_path / "snapshot")

    from llm_stp.model_management.prepare import HuggingFacePrepareAdapter

    monkeypatch.setattr(HuggingFacePrepareAdapter, "_snapshot_download", fake_snapshot_download)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "prepare",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["items"][0]["phase"] == "prepare"
    assert payload["items"][0]["prepare_status"] == "completed"
    assert payload["items"][0]["source"] == "hf_mirror"
    assert calls[0]["endpoint"] == "https://hf-mirror.example"
    assert calls[0]["repo_id"] == "Qwen/Qwen3-0.6B"
