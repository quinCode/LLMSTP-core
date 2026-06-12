import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Union

from openai import OpenAI

try:
    from openai import (
        APIConnectionError,
        APITimeoutError,
        AuthenticationError,
        InternalServerError,
        NotFoundError,
        PermissionDeniedError,
        RateLimitError,
    )
except ImportError:  # pragma: no cover - supports older OpenAI SDK variants.
    APIConnectionError = APITimeoutError = AuthenticationError = InternalServerError = None
    NotFoundError = PermissionDeniedError = RateLimitError = None

from llm_stp.utils import exponential_backoff
from .base import BaseLLM, BaseLLMConfig, LLMGenerateConfig


class LLMBackendError(RuntimeError):
    pass


class LLMBackendFatalError(LLMBackendError):
    pass


class LLMBackendRetryableError(LLMBackendError):
    pass


class LLMBackendSafetyRefusal(LLMBackendError):
    pass


def _is_instance(error, error_type) -> bool:
    return error_type is not None and isinstance(error, error_type)


def _coerce_bool(value, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


@dataclass
class OpenAILLMConfig(BaseLLMConfig):
    llm_type: str = field(default="OpenAILLM")

    model_name: str = field(default=None)
    env_prefix: str = field(default=None)
    max_retries: int = field(default=6)
    timeout_seconds: float = field(default=60)
    retry_min_delay_seconds: float = field(default=1)
    retry_max_delay_seconds: float = field(default=30)
    retry_jitter: bool = field(default=True)


class OpenAILLM(BaseLLM):
    def __init__(self, config: OpenAILLMConfig):
        super().__init__(config)
        self._CLS = config.llm_type
        self._NAME = config.model_name

        self.env_prefix = config.env_prefix
        try:
            self.max_retries = int(config.max_retries)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"max_retries must be an integer, got {config.max_retries!r}") from exc
        try:
            self.timeout_seconds = float(config.timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"timeout_seconds must be a number, got {config.timeout_seconds!r}") from exc
        try:
            self.retry_min_delay_seconds = float(config.retry_min_delay_seconds)
            self.retry_max_delay_seconds = float(config.retry_max_delay_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("retry_min_delay_seconds and retry_max_delay_seconds must be numbers") from exc
        self.retry_jitter = _coerce_bool(config.retry_jitter, "retry_jitter")

        self.base_url = os.environ.get(f"{self.env_prefix}_OPENAI_BASE_URL")
        self.api_key = os.environ.get(f"{self.env_prefix}_OPENAI_API_KEY")
        if not self.base_url or not self.api_key:
            raise ValueError(
                f"{self.env_prefix}_OPENAI_BASE_URL and {self.env_prefix}_OPENAI_API_KEY "
                f"must be set in environment variables."
            )

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_seconds,
        )

    def _sanitize_error_message(self, error: Exception) -> str:
        message = str(error)
        if self.api_key:
            message = message.replace(self.api_key, "[REDACTED_API_KEY]")
        return message

    def _backend_error(self, error_cls, error: Exception):
        return error_cls(
            f"OpenAI backend error for model {self._NAME} with env prefix {self.env_prefix}: "
            f"{type(error).__name__}: {self._sanitize_error_message(error)}"
        )

    def _classify_error(self, error: Exception) -> LLMBackendError:
        message = str(error).lower()

        if (
            "安全" in str(error)
            or "敏感" in str(error)
            or "瀹夊叏" in str(error)
            or "鏁忔劅" in str(error)
            or "safety policy" in message
            or "content policy" in message
            or "sensitive content" in message
        ):
            return self._backend_error(LLMBackendSafetyRefusal, error)

        if (
            _is_instance(error, AuthenticationError)
            or _is_instance(error, PermissionDeniedError)
            or _is_instance(error, NotFoundError)
            or isinstance(error, PermissionError)
            or "invalid api key" in message
            or "incorrect api key" in message
            or "authentication" in message
            or "permission" in message
            or "model_not_found" in message
            or "insufficient_quota" in message
            or "quota" in message
        ):
            return self._backend_error(LLMBackendFatalError, error)

        if (
            _is_instance(error, APITimeoutError)
            or _is_instance(error, APIConnectionError)
            or _is_instance(error, RateLimitError)
            or _is_instance(error, InternalServerError)
            or isinstance(error, TimeoutError)
            or "timeout" in message
            or "timed out" in message
            or "connection" in message
            or "rate limit" in message
            or "429" in message
            or "500" in message
            or "502" in message
            or "503" in message
            or "504" in message
        ):
            return self._backend_error(LLMBackendRetryableError, error)

        return self._backend_error(LLMBackendRetryableError, error)

    def _sleep_before_retry(self, retry_count: int):
        if self.retry_jitter:
            exponential_backoff(
                retry_count,
                base_delay=self.retry_min_delay_seconds,
                max_delay=self.retry_max_delay_seconds,
            )
            return

        delay = min(
            self.retry_min_delay_seconds * (2 ** retry_count),
            self.retry_max_delay_seconds,
        )
        time.sleep(delay)

    def generate(
        self, messages: List[Dict[str, str]], config: LLMGenerateConfig
    ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        retry_count = 0
        while retry_count < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self._NAME,
                    messages=messages,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    logprobs=config.logprobs,
                    seed=config.seed,
                )

                if response.choices is None:
                    print("Cannot find choices in Response:", response)
                    messages.append({"role": "assistant", "content": "I'm sorry, but I can't fulfill this request."})
                else:
                    content = response.choices[0].message.content
                    messages.append({"role": "assistant", "content": content})

                    if response.usage is not None:
                        self.update(response.usage.prompt_tokens, response.usage.completion_tokens, 1)

                    if config.logprobs:
                        logs = response.choices[0].logprobs.token_logprobs
                        return messages, logs

                return messages
            except Exception as exc:
                backend_error = self._classify_error(exc)
                if isinstance(backend_error, LLMBackendSafetyRefusal):
                    messages.append({"role": "assistant", "content": "I'm sorry, I can't help with that."})
                    print(f"API request Safety Issue, {self._NAME}, Error: {backend_error}, returning safety message.")
                    return messages
                if isinstance(backend_error, LLMBackendFatalError):
                    raise backend_error from exc

                retry_count += 1
                if retry_count >= self.max_retries:
                    raise RuntimeError(
                        f"API request failed when testing model {self._NAME}, "
                        f"tried: {self.max_retries}, Error: {backend_error}"
                    ) from exc

                print(
                    f"API request failed when testing model {self._NAME}, "
                    f"retrying {retry_count}/{self.max_retries}... Error: {backend_error}"
                )
                self._sleep_before_retry(retry_count)

        return messages

    def continual_generate(
        self, messages: List[Dict[str, str]], config: LLMGenerateConfig
    ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        return self.generate(messages, config)

    def load_model(self):
        pass

    def release_model(self):
        pass
