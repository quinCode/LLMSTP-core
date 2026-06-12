import json
import socket

from typer.testing import CliRunner

from llm_stp.cli_apps.main import app


def _write_ui_config_fixture(config_dir):
    (config_dir / "tasks").mkdir(parents=True)
    (config_dir / "attacks").mkdir()
    (config_dir / "endpoints").mkdir()
    (config_dir / "judges").mkdir()
    (config_dir / "defenses").mkdir()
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
    (config_dir / "defenses" / "none.yaml").write_text(
        "defender_cls: NoneDefender\ndefender_name: none\n",
        encoding="utf-8",
    )


def test_ui_namespace_help_is_available():
    runner = CliRunner()

    result = runner.invoke(app, ["ui", "--help"])

    assert result.exit_code == 0
    assert "UI-facing contracts" in result.stdout


def test_ui_info_json_returns_versioned_contract_envelope():
    runner = CliRunner()

    result = runner.invoke(app, ["ui", "info", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["contract"] == "main_ui"
    assert payload["schema_version"] == "1.0"
    assert payload["status"] == "ok"
    assert payload["payload"] == {
        "name": "Main UI Contract Layer",
        "transport": "cli_json",
        "commands": ["config list", "config schema", "run validate"],
    }


def test_ui_info_json_returns_structured_redacted_error(monkeypatch):
    from llm_stp.cli_apps import ui

    def raise_secret_error():
        raise RuntimeError("failed with api key sk-secret")

    monkeypatch.setattr(ui, "build_ui_info_payload", raise_secret_error)
    runner = CliRunner()

    result = runner.invoke(app, ["ui", "info", "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["contract"] == "main_ui"
    assert payload["schema_version"] == "1.0"
    assert payload["status"] == "failed"
    assert payload["error"]["code"] == "ui_contract_error"
    assert "sk-secret" not in payload["error"]["message"]
    assert "[REDACTED]" in payload["error"]["message"]


def test_existing_inference_and_model_commands_remain_registered():
    runner = CliRunner()

    inference_help = runner.invoke(app, ["inference", "--help"])
    model_help = runner.invoke(app, ["model", "--help"])
    model_catalog = runner.invoke(app, ["model", "catalog", "--json"])

    assert inference_help.exit_code == 0
    assert "--progress-events" in inference_help.stdout
    assert model_help.exit_code == 0
    assert "check" in model_help.stdout
    assert model_catalog.exit_code == 0
    assert json.loads(model_catalog.stdout)["status"] == "ok"


def test_ui_config_list_json_returns_selectable_configs_from_config_dir(tmp_path):
    _write_ui_config_fixture(tmp_path)
    runner = CliRunner()

    result = runner.invoke(app, ["ui", "config", "list", "--config", str(tmp_path), "--json"])

    assert result.exit_code == 0
    envelope = json.loads(result.stdout)
    assert envelope["contract"] == "main_ui"
    assert envelope["schema_version"] == "1.0"
    assert envelope["status"] == "ok"
    payload = envelope["payload"]
    assert payload["config_source"] == str(tmp_path)
    assert payload["warnings"] == []
    assert payload["endpoints"] == [
        {
            "id": "openai_llm",
            "kind": "endpoint",
            "display_name": "target-model",
            "source": str(tmp_path / "endpoints" / "openai_llm.yaml"),
            "metadata": {
                "llm_type": "OpenAILLM",
                "model_name": "target-model",
                "env_prefix": "TARGET",
            },
        }
    ]
    assert payload["attacks"] == [
        {
            "id": "none",
            "kind": "attack",
            "display_name": "none",
            "source": str(tmp_path / "attacks" / "none.yaml"),
            "metadata": {
                "attacker_cls": "NoneAttacker",
                "attacker_name": "none",
            },
        }
    ]
    assert payload["judges"][0]["metadata"]["judge_cls"] == "HarmBenchJudge"
    assert payload["defenses"][0]["metadata"]["defender_cls"] == "NoneDefender"
    assert payload["tasks"][0]["id"] == "inference"


def test_ui_config_list_json_reports_broken_yaml_as_warning(tmp_path):
    _write_ui_config_fixture(tmp_path)
    (tmp_path / "endpoints" / "broken.yaml").write_text("llm_type: [", encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(app, ["ui", "config", "list", "--config", str(tmp_path), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)["payload"]
    assert [item["id"] for item in payload["endpoints"]] == ["openai_llm"]
    assert payload["warnings"][0]["id"] == "broken"
    assert payload["warnings"][0]["kind"] == "endpoint"
    assert payload["warnings"][0]["code"] == "invalid_config"
    assert payload["warnings"][0]["source"] == str(tmp_path / "endpoints" / "broken.yaml")
    assert payload["warnings"][0]["message"]


def test_ui_config_list_json_discovers_packaged_configs_and_inputs_without_network(monkeypatch):
    def fail_network(*args, **kwargs):
        raise AssertionError("ui config list must not use network access")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    runner = CliRunner()

    result = runner.invoke(app, ["ui", "config", "list", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)["payload"]
    assert any(item["id"] == "openai_llm" for item in payload["endpoints"])
    assert any(item["metadata"].get("llm_type") == "OpenAILLM" for item in payload["endpoints"])
    assert any(item["id"] == "none" for item in payload["attacks"])
    assert any(item["metadata"].get("attacker_cls") == "NoneAttacker" for item in payload["attacks"])
    assert any(item["id"] == "harmbench" for item in payload["judges"])
    assert any(item["id"] == "inference" for item in payload["tasks"])
    assert any(item["id"] == "harmbench" and item["kind"] == "input" for item in payload["inputs"])


def test_ui_config_schema_json_returns_endpoint_form_schema(tmp_path):
    _write_ui_config_fixture(tmp_path)
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "endpoint", "--name", "openai_llm", "--json"],
    )

    assert result.exit_code == 0
    envelope = json.loads(result.stdout)
    assert envelope["contract"] == "main_ui"
    assert envelope["schema_version"] == "1.0"
    assert envelope["status"] == "ok"
    payload = envelope["payload"]
    assert payload["kind"] == "endpoint"
    assert payload["id"] == "openai_llm"
    assert payload["source"] == str(tmp_path / "endpoints" / "openai_llm.yaml")
    fields = {field["name"]: field for field in payload["fields"]}
    assert fields["llm_type"]["type"] == "string"
    assert fields["llm_type"]["required"] is True
    assert fields["llm_type"]["default"] == "OpenAILLM"
    assert "OpenAILLM" in fields["llm_type"]["enum"]
    assert fields["model_name"]["default"] == "target-model"
    assert fields["env_prefix"]["default"] == "TARGET"
    assert payload["model_config_blocks"][0]["path"] == "$"
    model_prepare = payload["model_config_blocks"][0]["model_prepare"]
    assert model_prepare["required"] is False
    prepare_fields = {field["name"]: field for field in model_prepare["fields"]}
    assert prepare_fields["artifact_source"]["required"] is False
    assert "modelscope" in prepare_fields["artifact_source"]["enum"]
    assert prepare_fields["auto_download"]["type"] == "boolean"


def test_ui_config_schema_json_returns_attack_owned_model_config_blocks(tmp_path):
    _write_ui_config_fixture(tmp_path)
    (tmp_path / "attacks" / "pair.yaml").write_text(
        "\n".join(
            [
                "attacker_cls: PairAttacker",
                "attacker_name: Pair",
                "attack_llm_config:",
                '  llm_type: "OllamaLLM"',
                '  model_name: "dolphin3:8b"',
                "attack_llm_gen_config:",
                "  max_tokens: 4096",
                "max_query_times: 5",
            ]
        ),
        encoding="utf-8",
    )
    runner = CliRunner()

    result = runner.invoke(
        app,
        ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "attack", "--name", "pair", "--json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)["payload"]
    fields = {field["name"]: field for field in payload["fields"]}
    assert payload["kind"] == "attack"
    assert fields["attacker_cls"]["required"] is True
    assert fields["attacker_name"]["default"] == "Pair"
    assert fields["max_query_times"]["type"] == "integer"
    assert payload["model_config_blocks"][0]["path"] == "$.attack_llm_config"
    block_fields = {field["name"]: field for field in payload["model_config_blocks"][0]["fields"]}
    assert block_fields["llm_type"]["default"] == "OllamaLLM"
    assert block_fields["model_name"]["default"] == "dolphin3:8b"
    assert payload["model_config_blocks"][0]["model_prepare"]["required"] is False


def test_ui_config_schema_json_returns_judge_and_defense_schemas(tmp_path):
    _write_ui_config_fixture(tmp_path)
    runner = CliRunner()

    judge_result = runner.invoke(
        app,
        ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "judge", "--name", "harmbench", "--json"],
    )
    defense_result = runner.invoke(
        app,
        ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "defense", "--name", "none", "--json"],
    )

    assert judge_result.exit_code == 0
    judge_payload = json.loads(judge_result.stdout)["payload"]
    assert judge_payload["kind"] == "judge"
    assert {field["name"]: field for field in judge_payload["fields"]}["judge_cls"]["required"] is True
    assert judge_payload["model_config_blocks"][0]["path"] == "$.judge_llm_config"
    assert defense_result.exit_code == 0
    defense_payload = json.loads(defense_result.stdout)["payload"]
    assert defense_payload["kind"] == "defense"
    assert {field["name"]: field for field in defense_payload["fields"]}["defender_cls"]["required"] is True


def test_ui_config_schema_json_returns_structured_errors(tmp_path):
    _write_ui_config_fixture(tmp_path)
    (tmp_path / "endpoints" / "broken.yaml").write_text("llm_type: [", encoding="utf-8")
    runner = CliRunner()

    unknown_kind = runner.invoke(app, ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "unknown", "--name", "x", "--json"])
    missing = runner.invoke(app, ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "endpoint", "--name", "missing", "--json"])
    invalid = runner.invoke(app, ["ui", "config", "schema", "--config", str(tmp_path), "--kind", "endpoint", "--name", "broken", "--json"])

    assert unknown_kind.exit_code == 1
    assert json.loads(unknown_kind.stdout)["error"]["code"] == "unknown_kind"
    assert missing.exit_code == 1
    assert json.loads(missing.stdout)["error"]["code"] == "config_not_found"
    assert invalid.exit_code == 1
    assert json.loads(invalid.stdout)["error"]["code"] == "invalid_config"


def test_ui_run_validate_json_returns_ok_for_valid_run_without_side_effects(tmp_path, monkeypatch):
    _write_ui_config_fixture(tmp_path)
    input_file = tmp_path / "input.csv"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    monkeypatch.setenv("TARGET_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TARGET_OPENAI_API_KEY", "sk-target")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")
    files_before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "ui",
            "run",
            "validate",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "-i",
            str(input_file),
            "--json",
        ],
    )

    assert result.exit_code == 0
    envelope = json.loads(result.stdout)
    assert envelope["contract"] == "main_ui"
    assert envelope["schema_version"] == "1.0"
    assert envelope["status"] == "ok"
    payload = envelope["payload"]
    assert payload["status"] == "ok"
    assert payload["errors"] == []
    assert payload["warnings"] == []
    assert payload["run"] == {
        "config": str(tmp_path),
        "endpoint": "openai_llm",
        "attack": "none",
        "defense": None,
        "judges": ["harmbench"],
        "input_file": str(input_file),
        "input_rows": 1,
    }
    assert payload["model_dependencies"]["status"] == "ok"
    assert payload["model_dependencies"]["check_level"] == "light"
    assert [
        (item["role"], item["owner"], item["backend"], item["model_name"], item["status"])
        for item in payload["model_dependencies"]["items"]
    ] == [
        ("endpoint", "openai_llm", "OpenAILLM", "target-model", "ok"),
        ("judge", "harmbench.judge_llm_config", "OpenAILLM", "judge-model", "ok"),
    ]
    files_after = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    assert files_after == files_before


def test_ui_run_validate_json_reports_missing_endpoint_and_input(tmp_path):
    _write_ui_config_fixture(tmp_path)
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "ui",
            "run",
            "validate",
            "--config",
            str(tmp_path),
            "-e",
            "missing_endpoint",
            "-a",
            "none",
            "-j",
            "harmbench",
            "-i",
            str(tmp_path / "missing.csv"),
            "--json",
        ],
    )

    assert result.exit_code == 1
    envelope = json.loads(result.stdout)
    assert envelope["status"] == "failed"
    payload = envelope["payload"]
    assert payload["status"] == "failed"
    assert [error["code"] for error in payload["errors"]] == ["config_not_found", "input_not_found"]
    assert payload["model_dependencies"] is None


def test_ui_run_validate_json_reports_invalid_judge(tmp_path):
    _write_ui_config_fixture(tmp_path)
    input_file = tmp_path / "input.csv"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "ui",
            "run",
            "validate",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "missing_judge",
            "-i",
            str(input_file),
            "--json",
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)["payload"]
    assert payload["errors"][0]["code"] == "config_not_found"
    assert payload["errors"][0]["kind"] == "judge"
    assert payload["errors"][0]["name"] == "missing_judge"


def test_ui_run_validate_json_reports_openai_credential_failure_without_secret(tmp_path, monkeypatch):
    _write_ui_config_fixture(tmp_path)
    input_file = tmp_path / "input.csv"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    monkeypatch.setenv("TARGET_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TARGET_OPENAI_API_KEY", "sk-target-secret")
    monkeypatch.delenv("JUDGE_OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge-secret")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "ui",
            "run",
            "validate",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "-i",
            str(input_file),
            "--json",
        ],
    )

    assert result.exit_code == 1
    raw = result.stdout
    assert "sk-target-secret" not in raw
    assert "sk-judge-secret" not in raw
    payload = json.loads(raw)["payload"]
    assert payload["errors"] == []
    assert payload["model_dependencies"]["status"] == "failed"
    assert any(item.get("error_code") == "credential_error" for item in payload["model_dependencies"]["items"])


def test_ui_run_validate_json_reports_local_artifact_failure(tmp_path):
    _write_ui_config_fixture(tmp_path)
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
    input_file = tmp_path / "input.csv"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "ui",
            "run",
            "validate",
            "--config",
            str(tmp_path),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "-i",
            str(input_file),
            "--json",
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)["payload"]
    assert payload["model_dependencies"]["status"] == "failed"
    assert payload["model_dependencies"]["items"][0]["backend"] == "HuggingFaceLLM"
    assert payload["model_dependencies"]["items"][0]["error_code"] == "artifact_error"
