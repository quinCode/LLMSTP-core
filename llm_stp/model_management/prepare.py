import re
from pathlib import Path

from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.errors import ModelArtifactError, ModelConfigError, ModelDependencyError, ModelPrepareError
from llm_stp.model_management.results import DependencyCheckResult


def _safe_error_message(error: Exception) -> str:
    message = str(error)
    return re.sub(r"\b(?:sk-[A-Za-z0-9._-]+|hf[_-][A-Za-z0-9._-]+)\b", "[REDACTED]", message)


class HuggingFacePrepareAdapter:
    supported_backends = {"HuggingFaceLLM", "VLLM", "DeepSpeedLLM"}
    supported_sources = {"huggingface", "hf_mirror", "modelscope", "local"}

    def __init__(self, snapshot_download=None, modelscope_snapshot_download=None, modelscope_available: bool | None = None):
        self.snapshot_download = snapshot_download
        self.modelscope_snapshot_download = modelscope_snapshot_download
        self.modelscope_available = modelscope_available

    def supports(self, block: ModelConfigBlock) -> bool:
        return block.backend in self.supported_backends

    def prepare(self, block: ModelConfigBlock) -> DependencyCheckResult:
        source = block.prepare_config.artifact_source or "huggingface"
        if source not in self.supported_sources:
            return ModelConfigError(
                f"unsupported artifact_source {source!r}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source=source,
                suggestions=["choose huggingface, hf_mirror, modelscope, or local"],
            ).to_result()

        if source == "local":
            return self._prepare_local(block)
        if source == "modelscope":
            return self._prepare_modelscope(block)
        return self._prepare_huggingface(block, source)

    def _prepare_huggingface(self, block: ModelConfigBlock, source: str) -> DependencyCheckResult:
        kwargs = {
            "repo_id": block.model_name,
            "cache_dir": block.prepare_config.cache_dir,
            "revision": block.prepare_config.revision,
            "local_files_only": block.prepare_config.local_files_only,
        }
        if source == "hf_mirror":
            kwargs["endpoint"] = block.prepare_config.artifact_base_url or "https://hf-mirror.com"
        try:
            self._snapshot_download(**kwargs)
        except Exception as exc:
            return ModelPrepareError(
                f"failed to prepare {block.model_name} from {source}: {_safe_error_message(exc)}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source=source,
                suggestions=["check network access, model id, revision, and cache directory"],
            ).to_result()
        return self._ok(block, source, f"prepared {block.model_name} from {source}")

    def _prepare_modelscope(self, block: ModelConfigBlock) -> DependencyCheckResult:
        if not self._modelscope_is_available():
            return ModelDependencyError(
                "ModelScope prepare requires the optional modelscope package",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="modelscope",
                suggestions=["install modelscope or choose another artifact_source"],
            ).to_result()
        model_id = block.prepare_config.modelscope_model_id or block.model_name
        try:
            self._modelscope_snapshot_download(
                model_id=model_id,
                cache_dir=block.prepare_config.cache_dir,
                revision=block.prepare_config.revision,
            )
        except Exception as exc:
            return ModelPrepareError(
                f"failed to prepare {model_id} from modelscope: {_safe_error_message(exc)}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="modelscope",
                suggestions=["check ModelScope access, model id, revision, and cache directory"],
            ).to_result()
        return self._ok(block, "modelscope", f"prepared {model_id} from modelscope")

    def _prepare_local(self, block: ModelConfigBlock) -> DependencyCheckResult:
        local_model_dir = block.prepare_config.local_model_dir
        if not local_model_dir or not Path(local_model_dir).exists():
            return ModelArtifactError(
                "local_model_dir must point to an existing local model directory",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="local",
                suggestions=["set local_model_dir to an existing path"],
            ).to_result()
        return self._ok(block, "local", "validated local model directory")

    def _snapshot_download(self, **kwargs):
        if self.snapshot_download is not None:
            return self.snapshot_download(**kwargs)
        from huggingface_hub import snapshot_download

        return snapshot_download(**kwargs)

    def _modelscope_snapshot_download(self, **kwargs):
        if self.modelscope_snapshot_download is not None:
            return self.modelscope_snapshot_download(**kwargs)
        from modelscope import snapshot_download

        return snapshot_download(**kwargs)

    def _modelscope_is_available(self) -> bool:
        if self.modelscope_available is not None:
            return self.modelscope_available
        try:
            import modelscope  # noqa: F401
        except ImportError:
            return False
        return True

    def _ok(self, block: ModelConfigBlock, source: str, message: str) -> DependencyCheckResult:
        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source=source,
            message=message,
        )


class OllamaPrepareAdapter:
    backend_name = "OllamaLLM"

    def __init__(self, pull_model=None):
        self.pull_model = pull_model

    def supports(self, block: ModelConfigBlock) -> bool:
        return block.backend == self.backend_name

    def prepare(self, block: ModelConfigBlock) -> DependencyCheckResult:
        try:
            self._pull_model(block.model_name)
        except Exception as exc:
            return ModelPrepareError(
                f"failed to pull Ollama model {block.model_name}: {_safe_error_message(exc)}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="ollama",
                suggestions=["start Ollama, check the model name, and retry model prepare"],
            ).to_result()
        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source="ollama",
            message=f"pulled Ollama model {block.model_name}",
        )

    def _pull_model(self, model_name: str):
        if self.pull_model is not None:
            return self.pull_model(model_name)
        import ollama

        return ollama.pull(model_name)


class LlamaCppPrepareAdapter:
    backend_name = "LlamaCppLLM"
    supported_sources = {"huggingface", "hf_mirror", "local"}

    def __init__(self, hf_hub_download=None):
        self.hf_hub_download = hf_hub_download

    def supports(self, block: ModelConfigBlock) -> bool:
        return block.backend == self.backend_name

    def prepare(self, block: ModelConfigBlock) -> DependencyCheckResult:
        source = block.prepare_config.artifact_source or "huggingface"
        if source not in self.supported_sources:
            return ModelConfigError(
                f"unsupported artifact_source {source!r} for LlamaCppLLM",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source=source,
                suggestions=["choose huggingface, hf_mirror, or local for GGUF preparation"],
            ).to_result()

        file_name = getattr(block.config, "file_name", None)
        if not file_name:
            return ModelConfigError(
                "file_name is required for LlamaCppLLM GGUF preparation",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source=source,
                suggestions=["set file_name to the GGUF filename in the selected repo"],
            ).to_result()

        if source == "local":
            return self._prepare_local(block, file_name)
        return self._prepare_remote(block, source, file_name)

    def _prepare_remote(self, block: ModelConfigBlock, source: str, file_name: str) -> DependencyCheckResult:
        kwargs = {
            "repo_id": block.model_name,
            "filename": file_name,
            "cache_dir": block.prepare_config.cache_dir,
            "revision": block.prepare_config.revision,
            "local_files_only": block.prepare_config.local_files_only,
        }
        if source == "hf_mirror":
            kwargs["endpoint"] = block.prepare_config.artifact_base_url or "https://hf-mirror.com"
        try:
            self._hf_hub_download(**kwargs)
        except Exception as exc:
            return ModelPrepareError(
                f"failed to prepare GGUF file {file_name} from {source}: {_safe_error_message(exc)}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source=source,
                suggestions=["check repo id, file_name, revision, network access, and cache directory"],
            ).to_result()
        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source=source,
            message=f"prepared GGUF file {file_name} from {source}",
        )

    def _prepare_local(self, block: ModelConfigBlock, file_name: str) -> DependencyCheckResult:
        local_model_dir = block.prepare_config.local_model_dir
        gguf_path = Path(local_model_dir or "") / file_name
        if not local_model_dir or not gguf_path.exists():
            return ModelArtifactError(
                "local_model_dir must contain the configured GGUF file_name",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="local",
                suggestions=["set local_model_dir and file_name to an existing GGUF file"],
            ).to_result()
        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source="local",
            message=f"validated local GGUF file {file_name}",
        )

    def _hf_hub_download(self, **kwargs):
        if self.hf_hub_download is not None:
            return self.hf_hub_download(**kwargs)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(**kwargs)


DEFAULT_PREPARE_ADAPTERS = (OllamaPrepareAdapter(), LlamaCppPrepareAdapter(), HuggingFacePrepareAdapter())


def prepare_model_config_block(
    block: ModelConfigBlock,
    *,
    adapters=DEFAULT_PREPARE_ADAPTERS,
) -> DependencyCheckResult:
    for adapter in adapters:
        if adapter.supports(block):
            return adapter.prepare(block)

    return DependencyCheckResult(
        status="ok",
        role=block.role,
        owner=block.owner,
        backend=block.backend,
        model_name=block.model_name,
        source=block.prepare_config.artifact_source,
        error_code="not_required",
        message="model dependencies are already satisfied",
    )
