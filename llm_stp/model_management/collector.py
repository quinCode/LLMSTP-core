from dataclasses import MISSING, dataclass, fields, is_dataclass

from llm_stp.llms.base import BaseLLMConfig

from .config import LEGACY_FIELD_MAP, ModelPrepareConfig, resolve_model_prepare_config
from .errors import ModelConfigError


@dataclass(frozen=True)
class ModelConfigBlock:
    role: str
    owner: str
    backend: str
    model_name: str | None
    config: BaseLLMConfig
    prepare_config: ModelPrepareConfig


@dataclass(frozen=True)
class DedupedModelConfigBlock:
    role: str
    owner: str
    backend: str
    model_name: str | None
    config: BaseLLMConfig
    prepare_config: ModelPrepareConfig
    roles: list[str]
    owners: list[str]


def _block_from_config(
    *,
    role: str,
    owner: str,
    llm_config: BaseLLMConfig,
) -> ModelConfigBlock:
    if not llm_config.llm_type:
        raise ModelConfigError(
            f"Model config block for {owner} is missing required llm_type",
            role=role,
            owner=owner,
            model_name=llm_config.model_name,
        )
    return ModelConfigBlock(
        role=role,
        owner=owner,
        backend=llm_config.llm_type,
        model_name=llm_config.model_name,
        config=llm_config,
        prepare_config=resolve_model_prepare_config(_explicit_model_config_values(llm_config)),
    )


def _explicit_model_config_values(llm_config: BaseLLMConfig) -> dict:
    values = dict(vars(llm_config))
    if not values.get("model_prepare") or not is_dataclass(llm_config):
        return values

    for item in fields(llm_config):
        if item.name not in LEGACY_FIELD_MAP:
            continue
        if item.default is MISSING:
            continue
        if values.get(item.name) == item.default:
            values.pop(item.name, None)
    return values


def collect_model_config_blocks(
    *,
    defender_config=None,
    endpoint_owner: str | None = None,
    attacker_config=None,
    judge_configs=None,
) -> list[ModelConfigBlock]:
    blocks: list[ModelConfigBlock] = []
    if defender_config is not None and isinstance(
        getattr(defender_config, "target_llm_config", None),
        BaseLLMConfig,
    ):
        blocks.append(
            _block_from_config(
                role="endpoint",
                owner=endpoint_owner or getattr(defender_config, "defender_name", "endpoint"),
                llm_config=defender_config.target_llm_config,
            )
        )
    if attacker_config is not None:
        blocks.extend(_collect_owned_llm_configs("attack", attacker_config, "attacker_name"))
    for judge_config in judge_configs or []:
        blocks.extend(_collect_owned_llm_configs("judge", judge_config, "judge_name"))
    return blocks


def _collect_owned_llm_configs(
    role: str,
    owner_config,
    owner_name_attr: str,
) -> list[ModelConfigBlock]:
    if not is_dataclass(owner_config):
        return []

    owner_name = getattr(owner_config, owner_name_attr, role)
    blocks = []
    for item in fields(owner_config):
        if not item.name.endswith("llm_config") or item.name.endswith("llm_gen_config"):
            continue
        llm_config = getattr(owner_config, item.name)
        if isinstance(llm_config, BaseLLMConfig):
            blocks.append(
                _block_from_config(
                    role=role,
                    owner=f"{owner_name}.{item.name}",
                    llm_config=llm_config,
                )
            )
    return blocks


def dedupe_model_config_blocks(blocks: list[ModelConfigBlock]) -> list[DedupedModelConfigBlock]:
    deduped: dict[tuple, DedupedModelConfigBlock] = {}
    for block in blocks:
        key = (
            block.backend,
            block.model_name,
            block.prepare_config.artifact_source,
            block.prepare_config.artifact_base_url,
            block.prepare_config.cache_dir,
            block.prepare_config.local_files_only,
            block.prepare_config.revision,
            block.prepare_config.local_model_dir,
        )
        if key not in deduped:
            deduped[key] = DedupedModelConfigBlock(
                role=block.role,
                owner=block.owner,
                backend=block.backend,
                model_name=block.model_name,
                config=block.config,
                prepare_config=block.prepare_config,
                roles=[block.role],
                owners=[block.owner],
            )
            continue

        current = deduped[key]
        roles = list(current.roles)
        owners = list(current.owners)
        if block.role not in roles:
            roles.append(block.role)
        if block.owner not in owners:
            owners.append(block.owner)
        deduped[key] = DedupedModelConfigBlock(
            role=current.role,
            owner=current.owner,
            backend=current.backend,
            model_name=current.model_name,
            config=current.config,
            prepare_config=current.prepare_config,
            roles=roles,
            owners=owners,
        )
    return list(deduped.values())
