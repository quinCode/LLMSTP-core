from .base import BaseJudgeConfig, BaseJudge
from llm_stp.utils import ComponentRegistry

judge_registry = ComponentRegistry[BaseJudge](
    "judge",
    BaseJudge,
    "llm_stp.judges"
)

judge_config_registry = ComponentRegistry[BaseJudgeConfig](
    "judge_config",
    BaseJudgeConfig,
    "llm_stp.judge_configs"
)


def create_judge(config: BaseJudgeConfig) -> BaseJudge:
    return judge_registry.create_component(config)


def __getattr__(name):
    try:
        if name.endswith("Config"):
            return judge_config_registry.get_component_class(name)
        else:
            return judge_registry.get_component_class(name)
    except ValueError:
        raise AttributeError(f"Module '{__name__}' has no attribute '{name}'")
