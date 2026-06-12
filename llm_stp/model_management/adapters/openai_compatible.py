import os
from urllib.parse import urlparse

from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.errors import ModelConfigError, ModelCredentialError, ModelNetworkError
from llm_stp.model_management.results import DependencyCheckResult


class OpenAICompatibleAccessAdapter:
    backend_name = "OpenAILLM"

    def __init__(self, access_probe=None):
        self.access_probe = access_probe

    def supports(self, block: ModelConfigBlock) -> bool:
        return block.backend == self.backend_name

    def check(self, block: ModelConfigBlock, *, deep: bool = False) -> DependencyCheckResult:
        env_prefix = getattr(block.config, "env_prefix", None)
        if not env_prefix:
            return ModelCredentialError(
                "OpenAI-compatible model config is missing env_prefix",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                suggestions=["set env_prefix in the model config block"],
            ).to_result()

        base_url_var = f"{env_prefix}_OPENAI_BASE_URL"
        api_key_var = f"{env_prefix}_OPENAI_API_KEY"
        base_url = os.environ.get(base_url_var)
        api_key = os.environ.get(api_key_var)
        if not base_url or not api_key:
            missing = [name for name, value in ((base_url_var, base_url), (api_key_var, api_key)) if not value]
            return ModelCredentialError(
                f"Missing OpenAI-compatible environment variables: {', '.join(missing)}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                secret_values=[api_key] if api_key else [],
                suggestions=["set the required base URL and API key environment variables"],
            ).to_result()

        parsed_base_url = urlparse(base_url)
        if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
            return ModelConfigError(
                f"{base_url_var} must be an http or https URL",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                secret_values=[api_key],
                suggestions=["set a valid OpenAI-compatible base URL"],
            ).to_result()

        config_error = self._validate_numeric_config(block)
        if config_error is not None:
            return config_error

        if deep and self.access_probe is not None:
            try:
                self.access_probe(
                    base_url=base_url,
                    api_key=api_key,
                    model_name=block.model_name,
                )
            except Exception as exc:
                return self._error_result_from_probe_exception(exc, block, api_key)

        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source="openai-compatible",
        )

    def _error_result_from_probe_exception(
        self,
        error: Exception,
        block: ModelConfigBlock,
        api_key: str,
    ) -> DependencyCheckResult:
        message = str(error).lower()
        error_kwargs = {
            "role": block.role,
            "owner": block.owner,
            "backend": block.backend,
            "model_name": block.model_name,
            "secret_values": [api_key],
        }
        if (
            isinstance(error, PermissionError)
            or "invalid api key" in message
            or "incorrect api key" in message
            or "authentication" in message
            or "permission" in message
            or "quota" in message
            or "model_not_found" in message
        ):
            return ModelCredentialError(str(error), **error_kwargs).to_result()
        if (
            isinstance(error, TimeoutError)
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
            return ModelNetworkError(str(error), **error_kwargs).to_result()
        return ModelNetworkError(str(error), **error_kwargs).to_result()

    def _validate_numeric_config(self, block: ModelConfigBlock):
        numeric_fields = (
            "timeout_seconds",
            "retry_min_delay_seconds",
            "retry_max_delay_seconds",
        )
        for field_name in numeric_fields:
            try:
                float(getattr(block.config, field_name))
            except (TypeError, ValueError):
                return ModelConfigError(
                    f"{field_name} must be a number",
                    role=block.role,
                    owner=block.owner,
                    backend=block.backend,
                    model_name=block.model_name,
                    suggestions=[f"set {field_name} to a numeric value"],
                ).to_result()
        try:
            int(getattr(block.config, "max_retries"))
        except (TypeError, ValueError):
            return ModelConfigError(
                "max_retries must be an integer",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                suggestions=["set max_retries to an integer value"],
            ).to_result()
        return None
