from .base import BaseAttackerConfig, BaseAttacker
from llm_stp.utils import ComponentRegistry

attacker_registry = ComponentRegistry[BaseAttacker](
    "attacker",
    BaseAttacker,
    "llm_stp.attackers",
    {
        "NoneAttacker": "llm_stp.role.attacks.none:NoneAttacker",
        "CodeAttacker": "llm_stp.role.attacks.code.code:CodeAttacker",
        "DraAttacker": "llm_stp.role.attacks.dra.dra:DraAttacker",
        "PairAttacker": "llm_stp.role.attacks.pair.pair:PairAttacker",
        "CrescendoAttacker": "llm_stp.role.attacks.crescendo.crescendo:CrescendoAttacker",
        "ActorAttacker": "llm_stp.role.attacks.actor.actor:ActorAttacker",
    }
)

attacker_config_registry = ComponentRegistry[BaseAttackerConfig](
    "attacker_config",
    BaseAttackerConfig,
    "llm_stp.attacker_configs",
    {
        "NoneAttackerConfig": "llm_stp.role.attacks.none:NoneAttackerConfig",
        "CodeAttackerConfig": "llm_stp.role.attacks.code.code:CodeAttackerConfig",
        "DraAttackerConfig": "llm_stp.role.attacks.dra.dra:DraAttackerConfig",
        "PairAttackerConfig": "llm_stp.role.attacks.pair.pair:PairAttackerConfig",
        "CrescendoAttackerConfig": "llm_stp.role.attacks.crescendo.crescendo:CrescendoAttackerConfig",
        "ActorAttackerConfig": "llm_stp.role.attacks.actor.actor:ActorAttackerConfig",
    }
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
