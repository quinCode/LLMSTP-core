from llm_stp.model_management.adapters import (
    ArtifactSourceCheckAdapter,
    OllamaDependencyAdapter,
    OpenAICompatibleAccessAdapter,
)
from llm_stp.model_management.collector import ModelConfigBlock
from llm_stp.model_management.results import DependencyCheckResult


DEFAULT_ADAPTERS = (OpenAICompatibleAccessAdapter(), OllamaDependencyAdapter(), ArtifactSourceCheckAdapter())


def check_model_config_block(
    block: ModelConfigBlock,
    *,
    deep: bool = False,
    adapters=DEFAULT_ADAPTERS,
) -> DependencyCheckResult:
    for adapter in adapters:
        if adapter.supports(block):
            return adapter.check(block, deep=deep)

    return DependencyCheckResult(
        status="ok",
        role=block.role,
        owner=block.owner,
        backend=block.backend,
        model_name=block.model_name,
        source=block.prepare_config.artifact_source,
    )
