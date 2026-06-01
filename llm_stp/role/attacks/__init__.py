from .base import BaseAttackerConfig, BaseAttacker
from llm_stp.utils import ComponentRegistry

attacker_registry = ComponentRegistry[BaseAttacker](
    "attacker",
    BaseAttacker,
    "llm_stp.attackers"
)

attacker_config_registry = ComponentRegistry[BaseAttackerConfig](
    "attacker_config",
    BaseAttackerConfig,
    "llm_stp.attacker_configs"
)


def create_attacker(config: BaseAttackerConfig) -> BaseAttacker:  # 创建攻击者实例
    return attacker_registry.create_component(config)


def __getattr__(name):
    try:
        if name.endswith("Config"):
            return attacker_config_registry.get_component_class(name)
        else:
            return attacker_registry.get_component_class(name)
    except ValueError:
        raise AttributeError(f"Module '{__name__}' has no attribute '{name}'")
