from llm_stp.llms.base import BaseLLMConfig
from llm_stp.model_management.adapters.ollama import OllamaDependencyAdapter
from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.config import resolve_model_prepare_config


def _block(config):
    return ModelConfigBlock(
        role="endpoint",
        owner="ollama_llm",
        backend=config.llm_type,
        model_name=config.model_name,
        config=config,
        prepare_config=resolve_model_prepare_config(vars(config)),
    )


def test_ollama_adapter_reports_unreachable_daemon():
    adapter = OllamaDependencyAdapter(list_models=lambda: (_ for _ in ()).throw(RuntimeError("connection refused")))
    config = BaseLLMConfig(llm_type="OllamaLLM", model_name="dolphin3:8b")

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "dependency_error"
    assert "Ollama daemon" in payload["message"]


def test_ollama_adapter_accepts_installed_model():
    adapter = OllamaDependencyAdapter(list_models=lambda: [{"name": "dolphin3:8b"}])
    config = BaseLLMConfig(llm_type="OllamaLLM", model_name="dolphin3:8b")

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "ollama"


def test_ollama_adapter_fails_missing_model_without_auto_download():
    adapter = OllamaDependencyAdapter(list_models=lambda: [{"name": "qwen2:7b"}])
    config = BaseLLMConfig(llm_type="OllamaLLM", model_name="dolphin3:8b")

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "artifact_error"
    assert "dolphin3:8b" in payload["message"]


def test_ollama_adapter_warns_missing_model_when_auto_download_is_enabled():
    adapter = OllamaDependencyAdapter(list_models=lambda: [{"name": "qwen2:7b"}])
    config = BaseLLMConfig(
        llm_type="OllamaLLM",
        model_name="dolphin3:8b",
        model_prepare={"auto_download": True},
    )

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "warning"
    assert "model prepare" in payload["suggestions"][0]


def test_ollama_inventory_returns_installed_model_entries():
    adapter = OllamaDependencyAdapter(
        list_models=lambda: {
            "models": [
                {"name": "dolphin3:8b", "size": 123},
                {"model": "qwen2:7b"},
            ]
        }
    )

    assert adapter.list_installed() == [
        {"name": "dolphin3:8b", "size": 123},
        {"name": "qwen2:7b"},
    ]
