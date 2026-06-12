from llm_stp.llms.openai_llm import OpenAILLMConfig
from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.config import ModelPrepareConfig
from llm_stp.model_management.adapters.openai_compatible import OpenAICompatibleAccessAdapter


def _openai_block():
    config = OpenAILLMConfig(model_name="gpt-test", env_prefix="TEST")
    return _block_for_config(config)


def _block_for_config(config):
    return ModelConfigBlock(
        role="endpoint",
        owner="openai_llm",
        backend="OpenAILLM",
        model_name="gpt-test",
        config=config,
        prepare_config=ModelPrepareConfig(),
    )


def test_openai_compatible_check_does_not_probe_remote_api_by_default(monkeypatch):
    calls = []
    monkeypatch.setenv("TEST_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-test")
    adapter = OpenAICompatibleAccessAdapter(
        access_probe=lambda **kwargs: calls.append(kwargs)
    )

    result = adapter.check(_openai_block(), deep=False)

    assert result.status == "ok"
    assert calls == []


def test_openai_compatible_deep_check_uses_explicit_access_probe(monkeypatch):
    calls = []
    monkeypatch.setenv("TEST_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-test")
    adapter = OpenAICompatibleAccessAdapter(
        access_probe=lambda **kwargs: calls.append(kwargs)
    )

    result = adapter.check(_openai_block(), deep=True)

    assert result.status == "ok"
    assert calls == [
        {
            "base_url": "https://api.example/v1",
            "api_key": "sk-test",
            "model_name": "gpt-test",
        }
    ]


def test_openai_compatible_check_rejects_invalid_base_url_shape(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_BASE_URL", "not-a-url")
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-test")
    adapter = OpenAICompatibleAccessAdapter()

    payload = adapter.check(_openai_block()).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "config_error"
    assert "TEST_OPENAI_BASE_URL" in payload["message"]


def test_openai_compatible_check_rejects_invalid_timeout_config(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-test")
    config = OpenAILLMConfig(
        model_name="gpt-test",
        env_prefix="TEST",
        timeout_seconds="slow",
    )
    adapter = OpenAICompatibleAccessAdapter()

    payload = adapter.check(_block_for_config(config)).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "config_error"
    assert "timeout_seconds" in payload["message"]


def test_openai_compatible_deep_check_classifies_auth_errors_without_leaking_secret(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-secret")

    def raise_auth(**kwargs):
        raise PermissionError("invalid api key sk-secret")

    adapter = OpenAICompatibleAccessAdapter(access_probe=raise_auth)

    payload = adapter.check(_openai_block(), deep=True).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "credential_error"
    assert "sk-secret" not in payload["message"]
    assert "[REDACTED]" in payload["message"]


def test_openai_compatible_deep_check_classifies_network_errors(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TEST_OPENAI_API_KEY", "sk-test")

    def raise_timeout(**kwargs):
        raise TimeoutError("request timed out")

    adapter = OpenAICompatibleAccessAdapter(access_probe=raise_timeout)

    payload = adapter.check(_openai_block(), deep=True).to_dict()

    assert payload["status"] == "failed"
    assert payload["error_code"] == "network_error"
