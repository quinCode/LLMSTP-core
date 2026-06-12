from llm_stp.llms.base import BaseLLMConfig
from llm_stp.model_management.adapters.artifacts import ArtifactSourceCheckAdapter
from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.config import resolve_model_prepare_config


def test_artifact_adapter_matches_supported_local_artifact_backends():
    adapter = ArtifactSourceCheckAdapter()

    assert [
        adapter.supports(_block(BaseLLMConfig(llm_type=backend, model_name="model")))
        for backend in ["HuggingFaceLLM", "VLLM", "DeepSpeedLLM", "LlamaCppLLM"]
    ] == [True, True, True, True]


def _block(config):
    return ModelConfigBlock(
        role="endpoint",
        owner="hf_llm",
        backend=config.llm_type,
        model_name=config.model_name,
        config=config,
        prepare_config=resolve_model_prepare_config(vars(config)),
    )


def test_huggingface_artifact_check_rejects_unsupported_source():
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={"artifact_source": "unknown"},
    )
    adapter = ArtifactSourceCheckAdapter()

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "config_error"
    assert "unknown" in payload["message"]


def test_local_artifact_check_requires_existing_local_model_dir(tmp_path):
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "local",
            "local_model_dir": str(tmp_path / "missing-model"),
        },
    )
    adapter = ArtifactSourceCheckAdapter()

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "artifact_error"
    assert "local_model_dir" in payload["message"]


def test_local_artifact_check_accepts_existing_local_model_dir(tmp_path):
    local_model = tmp_path / "local-model"
    local_model.mkdir()
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "local",
            "local_model_dir": str(local_model),
        },
    )
    adapter = ArtifactSourceCheckAdapter()

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "ok"
    assert payload["source"] == "local"


def test_local_files_only_requires_existing_cache_dir(tmp_path):
    config = BaseLLMConfig(
        llm_type="VLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "huggingface",
            "cache_dir": str(tmp_path / "missing-cache"),
            "local_files_only": True,
        },
    )
    adapter = ArtifactSourceCheckAdapter()

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "artifact_error"
    assert "cache_dir" in payload["message"]


def test_hf_mirror_artifact_check_rejects_invalid_mirror_url():
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "hf_mirror",
            "artifact_base_url": "not-a-url",
        },
    )
    adapter = ArtifactSourceCheckAdapter()

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "config_error"
    assert "artifact_base_url" in payload["message"]


def test_modelscope_artifact_check_reports_missing_optional_dependency():
    config = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={"artifact_source": "modelscope"},
    )
    adapter = ArtifactSourceCheckAdapter(modelscope_available=False)

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "dependency_error"
    assert "modelscope" in payload["message"].lower()


def test_llamacpp_artifact_check_requires_gguf_file_name():
    config = BaseLLMConfig(
        llm_type="LlamaCppLLM",
        model_name="unsloth/Qwen3-1.7B-GGUF",
    )
    adapter = ArtifactSourceCheckAdapter()

    payload = adapter.check(_block(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "config_error"
    assert "file_name" in payload["message"]
