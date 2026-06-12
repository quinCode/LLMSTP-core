import json
import socket

from typer.testing import CliRunner

from llm_stp.cli_apps.main import app
from llm_stp.model_management.adapters.ollama import OllamaDependencyAdapter


def test_model_catalog_json_returns_project_recommendations():
    runner = CliRunner()

    result = runner.invoke(app, ["model", "catalog", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "ok"
    assert payload["items"]
    assert {
        "backend",
        "model_name",
        "recommended_source",
        "notes",
    }.issubset(payload["items"][0])
    assert any(item["backend"] == "HuggingFaceLLM" for item in payload["items"])


def test_model_list_huggingface_json_lists_local_cache_entries(tmp_path):
    (tmp_path / "models--Qwen--Qwen3-0.6B").mkdir()
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "list",
            "--backend",
            "huggingface",
            "--path",
            str(tmp_path),
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload == {
        "backend": "huggingface",
        "models": [
            {
                "backend": "HuggingFaceLLM",
                "model_name": "Qwen/Qwen3-0.6B",
                "path": str(tmp_path / "models--Qwen--Qwen3-0.6B"),
            }
        ],
    }


def test_model_list_llamacpp_json_lists_local_gguf_files(tmp_path):
    gguf = tmp_path / "Qwen3-1.7B-Q8_0.gguf"
    gguf.write_text("fake", encoding="utf-8")
    runner = CliRunner()

    result = runner.invoke(
        app,
        [
            "model",
            "list",
            "--backend",
            "llamacpp",
            "--path",
            str(tmp_path),
            "--json",
        ],
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "backend": "llamacpp",
        "models": [
            {
                "backend": "LlamaCppLLM",
                "model_name": tmp_path.name,
                "file_name": "Qwen3-1.7B-Q8_0.gguf",
                "path": str(gguf),
            }
        ],
    }


def test_model_list_ollama_json_reuses_local_inventory_adapter(monkeypatch):
    def fake_list_models(self):
        return {"models": [{"name": "dolphin3:8b"}]}

    monkeypatch.setattr(OllamaDependencyAdapter, "_call_list_models", fake_list_models)
    runner = CliRunner()

    result = runner.invoke(app, ["model", "list", "--backend", "ollama", "--json"])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "backend": "ollama",
        "models": [{"name": "dolphin3:8b"}],
    }


def test_discovery_commands_do_not_query_online_services(tmp_path, monkeypatch):
    def fail_network(*args, **kwargs):
        raise AssertionError("network access is not allowed in discovery")

    monkeypatch.setattr(socket, "create_connection", fail_network)
    runner = CliRunner()

    catalog = runner.invoke(app, ["model", "catalog", "--json"])
    huggingface = runner.invoke(
        app,
        ["model", "list", "--backend", "huggingface", "--path", str(tmp_path), "--json"],
    )
    llamacpp = runner.invoke(
        app,
        ["model", "list", "--backend", "llamacpp", "--path", str(tmp_path), "--json"],
    )

    assert catalog.exit_code == 0
    assert huggingface.exit_code == 0
    assert llamacpp.exit_code == 0
