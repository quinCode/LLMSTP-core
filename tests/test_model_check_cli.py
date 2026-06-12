import json

from typer.testing import CliRunner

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


def test_model_check_json_returns_collected_model_items(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    monkeypatch.setenv("TARGET_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TARGET_OPENAI_API_KEY", "sk-target")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")
    runner = CliRunner()
    files_before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())

    result = runner.invoke(
        app,
        [
            "model",
            "check",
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
    assert payload["check_level"] == "light"
    assert [
        (item["role"], item["owner"], item["backend"], item["model_name"], item["status"])
        for item in payload["items"]
    ] == [
        ("endpoint", "openai_llm", "OpenAILLM", "target-model", "ok"),
        ("judge", "harmbench.judge_llm_config", "OpenAILLM", "judge-model", "ok"),
    ]
    files_after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    assert files_after == files_before


def test_model_check_json_reports_missing_openai_environment(tmp_path, monkeypatch):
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
            "check",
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

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert payload["items"][0]["role"] == "endpoint"
    assert payload["items"][0]["owner"] == "openai_llm"
    assert payload["items"][0]["error_code"] == "credential_error"
    assert "TARGET_OPENAI_BASE_URL" in payload["items"][0]["message"]
    assert "TARGET_OPENAI_API_KEY" in payload["items"][0]["message"]


def test_model_check_json_accepts_explicit_deep_check_level(tmp_path, monkeypatch):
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
            "check",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "--deep",
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["check_level"] == "deep"


def test_model_check_json_returns_structured_failure_for_invalid_config(tmp_path):
    _write_minimal_run_config(tmp_path)
    (tmp_path / "endpoints" / "openai_llm.yaml").write_text(
        'model_name: "missing-backend"\n',
        encoding="utf-8",
    )
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "check",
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

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert payload["items"][0]["status"] == "failed"
    assert payload["items"][0]["error_code"] == "config_error"
    assert "llm_type" in payload["items"][0]["message"]


def test_model_check_json_reports_missing_local_artifact(tmp_path):
    _write_minimal_run_config(tmp_path)
    (tmp_path / "endpoints" / "openai_llm.yaml").write_text(
        "\n".join(
            [
                'llm_type: "HuggingFaceLLM"',
                'model_name: "Qwen/Qwen3-0.6B"',
                "model_prepare:",
                '  artifact_source: "local"',
                f'  local_model_dir: "{(tmp_path / "missing-model").as_posix()}"',
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "judges" / "harmbench.yaml").write_text(
        "\n".join(
            [
                "judge_cls: HarmBenchJudge",
                "judge_name: harmbench",
                "judge_llm_config:",
                '  llm_type: "HuggingFaceLLM"',
                '  model_name: "judge-model"',
                "judge_llm_gen_config:",
                "  max_tokens: 8",
            ]
        ),
        encoding="utf-8",
    )
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "check",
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

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert payload["items"][0].get("backend") == "HuggingFaceLLM", payload
    assert payload["items"][0]["error_code"] == "artifact_error"
    assert "local_model_dir" in payload["items"][0]["message"]


def test_model_check_json_reports_unreachable_ollama_daemon(tmp_path, monkeypatch):
    _write_minimal_run_config(tmp_path)
    (tmp_path / "endpoints" / "openai_llm.yaml").write_text(
        "\n".join(
            [
                'llm_type: "OllamaLLM"',
                'model_name: "dolphin3:8b"',
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "judges" / "harmbench.yaml").write_text(
        "\n".join(
            [
                "judge_cls: HarmBenchJudge",
                "judge_name: harmbench",
                "judge_llm_config:",
                '  llm_type: "HuggingFaceLLM"',
                '  model_name: "judge-model"',
                "judge_llm_gen_config:",
                "  max_tokens: 8",
            ]
        ),
        encoding="utf-8",
    )

    def raise_daemon_error(self):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(OllamaDependencyAdapter, "_call_list_models", raise_daemon_error)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "check",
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

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "failed"
    assert payload["items"][0]["backend"] == "OllamaLLM"
    assert payload["items"][0]["error_code"] == "dependency_error"
    assert "Ollama daemon" in payload["items"][0]["message"]


def test_model_list_ollama_json_returns_installed_models(monkeypatch):
    def fake_list_models(self):
        return {"models": [{"name": "dolphin3:8b", "size": 123}]}

    monkeypatch.setattr(OllamaDependencyAdapter, "_call_list_models", fake_list_models)
    runner = CliRunner()

    result = runner.invoke(app, ["model", "list", "--backend", "ollama", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "backend": "ollama",
        "models": [{"name": "dolphin3:8b", "size": 123}],
    }
