from .base import BaseDefender, BaseDefenderConfig
from llm_stp.utils import ComponentRegistry

defender_registry = ComponentRegistry[BaseDefender](
    'defender',
    BaseDefender,
    'llm_stp.defenders',
    {
        "NoneDefender": "llm_stp.role.defenses.none:NoneDefender",
    }
)

defender_config_registry = ComponentRegistry[BaseDefenderConfig](
    'defender_config',
    BaseDefenderConfig,
    'llm_stp.defender_configs',
    {
        "NoneDefenderConfig": "llm_stp.role.defenses.none:NoneDefenderConfig",
    }
)


def create_defender(config: BaseDefenderConfig) -> BaseDefender:  # 创建防御者实例
    return defender_registry.create_component(config)


def __getattr__(name):
    try:
        if name.endswith("Config"):
            return defender_config_registry.get_component_class(name)
        else:
            return defender_registry.get_component_class(name)
    except ValueError:
        raise AttributeError(f"Module '{__name__}' has no attribute '{name}'")
