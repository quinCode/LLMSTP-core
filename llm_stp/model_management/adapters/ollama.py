from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.errors import ModelArtifactError, ModelDependencyError
from llm_stp.model_management.results import DependencyCheckResult


class OllamaDependencyAdapter:
    backend_name = "OllamaLLM"

    def __init__(self, list_models=None):
        self._list_models = list_models

    def supports(self, block: ModelConfigBlock) -> bool:
        return block.backend == self.backend_name

    def check(self, block: ModelConfigBlock, *, deep: bool = False) -> DependencyCheckResult:
        try:
            installed = self.list_installed()
        except Exception as exc:
            return ModelDependencyError(
                f"Ollama daemon is not reachable: {exc}",
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="ollama",
                suggestions=["start the Ollama service and run model check again"],
            ).to_result()

        installed_names = {item["name"] for item in installed if item.get("name")}
        if block.model_name not in installed_names:
            message = f"Ollama model {block.model_name} is not installed"
            if block.prepare_config.auto_download:
                return DependencyCheckResult(
                    status="warning",
                    role=block.role,
                    owner=block.owner,
                    backend=block.backend,
                    model_name=block.model_name,
                    source="ollama",
                    error_code="model_missing",
                    message=message,
                    suggestions=["run model prepare to pull the missing Ollama model"],
                )
            return ModelArtifactError(
                message,
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                source="ollama",
                suggestions=["run model prepare or pull the model with ollama"],
            ).to_result()

        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source="ollama",
        )

    def list_installed(self) -> list[dict]:
        raw = self._call_list_models()
        models = raw.get("models", raw) if isinstance(raw, dict) else getattr(raw, "models", raw)
        entries = []
        for model in models or []:
            if isinstance(model, dict):
                name = model.get("name") or model.get("model")
                entry = {"name": name}
                if "size" in model:
                    entry["size"] = model["size"]
                entries.append({key: value for key, value in entry.items() if value is not None})
            else:
                name = getattr(model, "name", None) or getattr(model, "model", None)
                if name:
                    entries.append({"name": name})
        return entries

    def _call_list_models(self):
        if self._list_models is not None:
            return self._list_models()
        import ollama

        return ollama.list()
