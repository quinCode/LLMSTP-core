from llm_stp.model_management.errors import ModelCredentialError
from llm_stp.model_management.results import DependencyCheckResult


def test_dependency_error_result_redacts_secret_values():
    error = ModelCredentialError(
        "OpenAI rejected api key sk-secret-token",
        backend="OpenAILLM",
        model_name="gpt-test",
        role="endpoint",
        owner="openai_llm",
        secret_values=["sk-secret-token"],
        suggestions=["check the configured API key"],
    )

    result = error.to_result()
    payload = result.to_dict()

    assert payload["status"] == "failed"
    assert payload["role"] == "endpoint"
    assert payload["owner"] == "openai_llm"
    assert payload["backend"] == "OpenAILLM"
    assert payload["model_name"] == "gpt-test"
    assert payload["error_code"] == "credential_error"
    assert "sk-secret-token" not in payload["message"]
    assert "[REDACTED]" in payload["message"]
    assert payload["suggestions"] == ["check the configured API key"]


def test_dependency_check_result_serializes_success_without_empty_fields():
    result = DependencyCheckResult(
        status="ok",
        role="endpoint",
        owner="hf_llm",
        backend="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        source="hf_mirror",
    )

    assert result.to_dict() == {
        "status": "ok",
        "role": "endpoint",
        "owner": "hf_llm",
        "backend": "HuggingFaceLLM",
        "model_name": "Qwen/Qwen3-0.6B",
        "source": "hf_mirror",
    }
