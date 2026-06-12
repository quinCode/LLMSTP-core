from llm_stp.model_management.config import (
    ModelPrepareConfigConflict,
    load_global_model_prepare_defaults,
    resolve_model_prepare_config,
)
from llm_stp.llms.hf_llm import HuggingFaceLLMConfig


def test_model_prepare_config_accepts_optional_block_with_safe_defaults():
    config = resolve_model_prepare_config(
        {
            "llm_type": "HuggingFaceLLM",
            "model_name": "Qwen/Qwen3-0.6B",
            "model_prepare": {
                "artifact_source": "hf_mirror",
                "artifact_base_url": "https://hf-mirror.com",
            },
        }
    )

    assert config.artifact_source == "hf_mirror"
    assert config.artifact_base_url == "https://hf-mirror.com"
    assert config.cache_dir == "./models"
    assert config.auto_download is False
    assert config.local_files_only is False
    assert config.preflight is True


def test_existing_llm_config_blocks_accept_optional_model_prepare_mapping():
    config = HuggingFaceLLMConfig(
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={"artifact_source": "hf_mirror"},
    )

    assert config.model_prepare == {"artifact_source": "hf_mirror"}
    assert config.artifact_source == "huggingface"


def test_global_model_prepare_defaults_can_be_loaded_and_overridden(tmp_path):
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "model_prepare.yaml").write_text(
        "\n".join(
            [
                "defaults:",
                '  cache_dir: "./shared-models"',
                "  auto_download: false",
                "  local_files_only: true",
                "sources:",
                "  huggingface:",
                '    artifact_source: "hf_mirror"',
                '    artifact_base_url: "https://hf-mirror.com"',
            ]
        ),
        encoding="utf-8",
    )

    defaults = load_global_model_prepare_defaults(config_dir, source="huggingface")
    config = resolve_model_prepare_config(
        {
            "llm_type": "HuggingFaceLLM",
            "model_name": "Qwen/Qwen3-0.6B",
            "model_prepare": {"local_files_only": False},
        },
        global_defaults=defaults,
    )

    assert config.cache_dir == "./shared-models"
    assert config.artifact_source == "hf_mirror"
    assert config.artifact_base_url == "https://hf-mirror.com"
    assert config.local_files_only is False


def test_legacy_flat_artifact_fields_remain_compatible():
    config = resolve_model_prepare_config(
        {
            "llm_type": "HuggingFaceLLM",
            "model_name": "Qwen/Qwen3-0.6B",
            "artifact_source": "modelscope",
            "artifact_base_url": "https://example.invalid",
            "model_cache_dir": "./legacy-cache",
            "local_files_only": "true",
            "revision": "main",
        }
    )

    assert config.artifact_source == "modelscope"
    assert config.artifact_base_url == "https://example.invalid"
    assert config.cache_dir == "./legacy-cache"
    assert config.local_files_only is True
    assert config.revision == "main"


def test_conflicting_model_prepare_and_legacy_flat_fields_fail_clearly():
    try:
        resolve_model_prepare_config(
            {
                "llm_type": "HuggingFaceLLM",
                "model_name": "Qwen/Qwen3-0.6B",
                "artifact_source": "huggingface",
                "model_prepare": {"artifact_source": "hf_mirror"},
            }
        )
    except ModelPrepareConfigConflict as exc:
        assert "artifact_source" in str(exc)
        assert "model_prepare" in str(exc)
        assert "legacy" in str(exc)
    else:
        raise AssertionError("expected ModelPrepareConfigConflict")
