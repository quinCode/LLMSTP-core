import importlib.util
from pathlib import Path
from urllib.parse import urlparse

from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.errors import (
    ModelArtifactError,
    ModelConfigError,
    ModelDependencyError,
)
from llm_stp.model_management.results import DependencyCheckResult


class ArtifactSourceCheckAdapter:
    supported_backends = {"HuggingFaceLLM", "VLLM", "DeepSpeedLLM", "LlamaCppLLM"}
    supported_sources = {"huggingface", "hf_mirror", "modelscope", "local"}

    def __init__(self, modelscope_available: bool | None = None):
        self.modelscope_available = modelscope_available

    def supports(self, block: ModelConfigBlock) -> bool:
        return block.backend in self.supported_backends

    def check(self, block: ModelConfigBlock, *, deep: bool = False) -> DependencyCheckResult:
        source = block.prepare_config.artifact_source or "huggingface"
        if source not in self.supported_sources:
            return self._config_error(block, f"unsupported artifact_source {source!r}")

        if block.backend == "LlamaCppLLM" and not getattr(block.config, "file_name", None):
            return self._config_error(block, "file_name is required for LlamaCppLLM GGUF artifacts")

        if source == "hf_mirror":
            mirror_url = block.prepare_config.artifact_base_url or "https://hf-mirror.com"
            parsed = urlparse(mirror_url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                return self._config_error(block, "artifact_base_url must be an http or https URL")

        if source == "modelscope" and not self._modelscope_is_available():
            return ModelDependencyError(
                "ModelScope artifact checks require the optional modelscope package",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source=source,
                suggestions=["install modelscope or choose another artifact_source"],
            ).to_result()

        if source == "local":
            local_model_dir = block.prepare_config.local_model_dir
            if not local_model_dir or not Path(local_model_dir).exists():
                return ModelArtifactError(
                    "local_model_dir must point to an existing local model directory",
                    role=block.role,
                    owner=block.owner,
                    backend=block.backend,
                    model_name=block.model_name,
                    source=source,
                    suggestions=["set local_model_dir to an existing path"],
                ).to_result()

        if block.prepare_config.local_files_only:
            cache_dir = Path(block.prepare_config.cache_dir)
            if not cache_dir.exists():
                return ModelArtifactError(
                    "cache_dir must exist when local_files_only=true",
                    role=block.role,
                    owner=block.owner,
                    backend=block.backend,
                    model_name=block.model_name,
                    source=source,
                    suggestions=["prepare the model cache or disable local_files_only"],
                ).to_result()

        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source=source,
        )

    def _modelscope_is_available(self) -> bool:
        if self.modelscope_available is not None:
            return self.modelscope_available
        return importlib.util.find_spec("modelscope") is not None

    def _config_error(self, block: ModelConfigBlock, message: str) -> DependencyCheckResult:
        return ModelConfigError(
            message,
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source=block.prepare_config.artifact_source,
        ).to_result()
