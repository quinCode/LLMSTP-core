from llm_stp.llms.base import BaseLLMConfig
from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.config import resolve_model_prepare_config
from llm_stp.model_management.prepare import HuggingFacePrepareAdapter, LlamaCppPrepareAdapter, OllamaPrepareAdapter


def _block(config):
    return ModelConfigBlock(
        role="endpoint",
        owner="hf_llm",
        backend=config.llm_type,
        model_name=config.model_name,
        config=config,
        prepare_config=resolve_model_prepare_config(vars(config)),
    )


def test_huggingface_prepare_uses_configured_source_exactly(tmp_path):
    calls = []
    adapter = HuggingFacePrepareAdapter(
        snapshot_download=lambda **kwargs: calls.append(kwargs) or str(tmp_path / "snapshot")
    )
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "huggingface",
            "cache_dir": str(tmp_path / "cache"),
            "revision": "main",
        },
    )

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "huggingface"
    assert "prepared" in payload["message"]
    assert calls == [
        {
            "repo_id": "Qwen/Qwen3-0.6B",
            "cache_dir": str(tmp_path / "cache"),
            "revision": "main",
            "local_files_only": False,
        }
    ]


def test_hf_mirror_prepare_uses_configured_or_default_endpoint(tmp_path):
    calls = []
    adapter = HuggingFacePrepareAdapter(
        snapshot_download=lambda **kwargs: calls.append(kwargs) or str(tmp_path / "snapshot")
    )
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "hf_mirror",
            "artifact_base_url": "https://hf-mirror.example",
            "cache_dir": str(tmp_path / "cache"),
        },
    )

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "hf_mirror"
    assert calls[0]["endpoint"] == "https://hf-mirror.example"


def test_modelscope_prepare_reports_missing_optional_dependency():
    adapter = HuggingFacePrepareAdapter(modelscope_available=False)
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={"artifact_source": "modelscope"},
    )

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "dependency_error"
    assert "modelscope" in payload["message"].lower()


def test_local_prepare_validates_without_network(tmp_path):
    calls = []
    local_model = tmp_path / "local-model"
    local_model.mkdir()
    adapter = HuggingFacePrepareAdapter(snapshot_download=lambda **kwargs: calls.append(kwargs))
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "local",
            "local_model_dir": str(local_model),
        },
    )

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "local"
    assert calls == []


def test_ollama_prepare_pulls_configured_model():
    calls = []
    adapter = OllamaPrepareAdapter(pull_model=lambda model_name: calls.append(model_name))
    config = BaseLLMConfig(llm_type="OllamaLLM", model_name="dolphin3:8b")

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "ollama"
    assert calls == ["dolphin3:8b"]


def test_llamacpp_prepare_downloads_configured_gguf_file_only(tmp_path):
    calls = []
    adapter = LlamaCppPrepareAdapter(
        hf_hub_download=lambda **kwargs: calls.append(kwargs) or str(tmp_path / "model.gguf")
    )
    config = BaseLLMConfig(
        llm_type="LlamaCppLLM",
        model_name="unsloth/Qwen3-1.7B-GGUF",
        model_prepare={
            "artifact_source": "huggingface",
            "cache_dir": str(tmp_path / "cache"),
            "revision": "main",
        },
    )
    config.file_name = "Qwen3-1.7B-Q8_0.gguf"

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "huggingface"
    assert calls == [
        {
            "repo_id": "unsloth/Qwen3-1.7B-GGUF",
            "filename": "Qwen3-1.7B-Q8_0.gguf",
            "cache_dir": str(tmp_path / "cache"),
            "revision": "main",
            "local_files_only": False,
        }
    ]


def test_prepare_failure_messages_redact_secret_like_tokens():
    def raise_secret(**kwargs):
        raise RuntimeError("download rejected for token hf_secret_123")

    adapter = HuggingFacePrepareAdapter(snapshot_download=raise_secret)
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={"artifact_source": "huggingface"},
    )

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert "hf_secret_123" not in payload["message"]
    assert "[REDACTED]" in payload["message"]


def test_prepare_failure_does_not_fallback_to_another_source():
    calls = []

    def raise_mirror_error(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("mirror unavailable")

    adapter = HuggingFacePrepareAdapter(snapshot_download=raise_mirror_error)
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "hf_mirror",
            "artifact_base_url": "https://hf-mirror.example",
        },
    )

    payload = adapter.prepare(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["source"] == "hf_mirror"
    assert len(calls) == 1
    assert calls[0]["endpoint"] == "https://hf-mirror.example"
