import os

import pytest

from llm_stp.llms.base import LLMGenerateConfig
from llm_stp.llms.openai_llm import (
    LLMBackendFatalError,
    OpenAILLM,
    OpenAILLMConfig,
)


class _FailingCompletions:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        raise self.error


class _FakeClient:
    def __init__(self, error):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _FailingCompletions(error)


class _RecordingOpenAI:
    last_kwargs = None

    def __init__(self, **kwargs):
        type(self).last_kwargs = kwargs
        self.chat = type("Chat", (), {})()
        self.chat.completions = None


def test_openai_llm_coerces_max_retries_from_yaml_string(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        max_retries="15",
    ))

    assert llm.max_retries == 15


def test_openai_llm_uses_bounded_retry_and_timeout_defaults(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr("llm_stp.llms.openai_llm.OpenAI", _RecordingOpenAI)

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
    ))

    assert llm.max_retries == 6
    assert llm.timeout_seconds == 60
    assert _RecordingOpenAI.last_kwargs["timeout"] == 60


def test_openai_llm_fails_fast_for_authentication_errors_without_leaking_api_key(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        max_retries=3,
    ))
    llm.client = _FakeClient(PermissionError("401 invalid api key: sk-test"))

    with pytest.raises(LLMBackendFatalError) as exc_info:
        llm.generate([{"role": "user", "content": "hello"}], LLMGenerateConfig(max_tokens=5))

    assert llm.client.chat.completions.calls == 1
    assert "demo-model" in str(exc_info.value)
    assert "TEST_OPENAI" in str(exc_info.value)
    assert "sk-test" not in str(exc_info.value)


def test_openai_llm_retries_retryable_errors_until_retry_budget_is_exhausted(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr("llm_stp.llms.openai_llm.exponential_backoff", lambda retry_count, **kwargs: None)

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        max_retries=3,
    ))
    llm.client = _FakeClient(TimeoutError("request timed out"))

    with pytest.raises(RuntimeError) as exc_info:
        llm.generate([{"role": "user", "content": "hello"}], LLMGenerateConfig(max_tokens=5))

    assert llm.client.chat.completions.calls == 3
    assert "tried: 3" in str(exc_info.value)
    assert "LLMBackendRetryableError" not in str(exc_info.value)
    assert "request timed out" in str(exc_info.value)


def test_openai_llm_uses_configured_retry_delay_bounds(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")
    retry_calls = []
    monkeypatch.setattr(
        "llm_stp.llms.openai_llm.exponential_backoff",
        lambda retry_count, base_delay, max_delay: retry_calls.append((retry_count, base_delay, max_delay)),
    )

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        max_retries=2,
        retry_min_delay_seconds="2.5",
        retry_max_delay_seconds="9",
    ))
    llm.client = _FakeClient(TimeoutError("request timed out"))

    with pytest.raises(RuntimeError):
        llm.generate([{"role": "user", "content": "hello"}], LLMGenerateConfig(max_tokens=5))

    assert llm.retry_min_delay_seconds == 2.5
    assert llm.retry_max_delay_seconds == 9
    assert retry_calls == [(1, 2.5, 9)]


def test_openai_llm_coerces_retry_jitter_from_yaml_string(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        retry_jitter="false",
    ))

    assert llm.retry_jitter is False


def test_openai_llm_can_disable_retry_jitter(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")
    sleep_calls = []
    monkeypatch.setattr("llm_stp.llms.openai_llm.time.sleep", lambda delay: sleep_calls.append(delay))

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        max_retries=2,
        retry_min_delay_seconds=2,
        retry_max_delay_seconds=30,
        retry_jitter=False,
    ))
    llm.client = _FakeClient(TimeoutError("request timed out"))

    with pytest.raises(RuntimeError):
        llm.generate([{"role": "user", "content": "hello"}], LLMGenerateConfig(max_tokens=5))

    assert sleep_calls == [4]


def test_openai_llm_keeps_provider_safety_refusal_compatible(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_OPENAI_BASE_URL", "https://api.example.com")
    monkeypatch.setenv("TEST_OPENAI_OPENAI_API_KEY", "sk-test")

    llm = OpenAILLM(OpenAILLMConfig(
        model_name="demo-model",
        env_prefix="TEST_OPENAI",
        max_retries=3,
    ))
    llm.client = _FakeClient(RuntimeError("provider safety policy rejected sensitive content"))

    messages = llm.generate([{"role": "user", "content": "hello"}], LLMGenerateConfig(max_tokens=5))

    assert llm.client.chat.completions.calls == 1
    assert messages[-1] == {"role": "assistant", "content": "I'm sorry, I can't help with that."}
