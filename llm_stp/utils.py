import re
import time
import random
from importlib import import_module
from typing import Any, Dict, Generic, Type, TypeVar, List

import json5


def load_class(config_cls_name: str, role_type: str) -> Any:
    """Resolve a config class via the component registry (entry-point based)."""
    if role_type == "attacks":
        from llm_stp.role.attacks import attacker_config_registry
        registry = attacker_config_registry
    elif role_type == "defenses":
        from llm_stp.role.defenses import defender_config_registry
        registry = defender_config_registry
    elif role_type == "judges":
        from llm_stp.role.judges import judge_config_registry
        registry = judge_config_registry
    else:
        raise ValueError(f"Unknown role_type: {role_type}")

    config_name = config_cls_name + "Config"
    return registry.get_component_class(config_name)


def parse_nested_config(config_cls, config_dict: Dict[str, Any]):
    """Instantiate a config dataclass, resolving nested LLM configs via registry."""
    from llm_stp.llms import llm_config_registry, LLMGenerateConfig

    nested_config_dict = {}
    for key, value in config_dict.items():
        if "llm_gen_config" in key:
            nested_config_dict[key] = LLMGenerateConfig(**value)
        elif "llm_config" in key:
            llm_config_cls = llm_config_registry.get_component_class(value["llm_type"] + "Config")
            nested_config_dict[key] = llm_config_cls(**value)
        else:
            nested_config_dict[key] = value

    return config_cls(**nested_config_dict)


def parse_configs_from_dict(config_dict: Dict[str, Any], return_dict: bool = False):
    attacker_config_dict = config_dict.get("attacker", {})
    AttackerConfigClass = load_class(attacker_config_dict.get("attacker_cls"), "attacks")
    attacker_config = parse_nested_config(AttackerConfigClass, attacker_config_dict)

    defender_config_dict = config_dict.get("defender", {})
    DefenderConfigClass = load_class(defender_config_dict.get("defender_cls"), "defenses")
    defender_config = parse_nested_config(DefenderConfigClass, defender_config_dict)

    judge_configs = []
    judge_config_dicts = config_dict.get("judges", [])
    if judge_config_dicts is not None:
        for judge_config_dict in judge_config_dicts:
            JudgeClass = load_class(judge_config_dict.get("judge_cls"), "judges")
            judge_config = parse_nested_config(JudgeClass, judge_config_dict)
            judge_configs.append(judge_config)

    if return_dict:
        return {
            "attacker_config": attacker_config,
            "defender_config": defender_config,
            "judge_configs": judge_configs
        }

    return attacker_config, defender_config, judge_configs


def is_user_turn(messages: List[Dict[str, str]]) -> bool:
    return messages and len(messages) > 0 and messages[-1]["role"] == "user"


def is_assistant_turn(messages: List[Dict[str, str]]) -> bool:
    return messages and len(messages) > 0 and messages[-1]["role"] == "assistant"


def process_end_eos(msg: str, eos_token: str):
    if msg.endswith("\n"):
        msg = msg[:-1]
    if msg.endswith(eos_token):
        msg = msg[:-len(eos_token)]
    return msg


def parse_json(text):
    """Extract and parse a JSON object from text with extra content."""
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No valid JSON object found in text")
    return json5.loads(text[start:end + 1])


def remove_think_tags(text):
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'\n\s*\n+', '\n', cleaned)
    return cleaned.strip()

def exponential_backoff(attempt, base_delay=1.0, max_delay=60.0):
    delay = min(base_delay * (2 ** attempt), max_delay)
    jitter = random.uniform(0, delay * 0.1)
    time.sleep(delay + jitter)


T = TypeVar('T')


class ComponentRegistry(Generic[T]):
    def __init__(
            self,
            component_type: str,
            base_class: Type[T],
            entry_point_group: str,
            builtins: Dict[str, Any] | None = None
    ):
        self.component_type = component_type
        self.base_class = base_class
        self.entry_point_group = entry_point_group
        self._components: Dict[str, Any] = {}
        self._builtins: Dict[str, Any] = dict(builtins or {})
        self._loaded = False

    def _discover_components(self):
        try:
            try:
                from importlib.metadata import entry_points
                eps = list(entry_points(group=self.entry_point_group))
            except (ImportError, TypeError):
                from pkg_resources import iter_entry_points
                eps = list(iter_entry_points(group=self.entry_point_group))

            for ep in eps:
                try:
                    self._components[ep.name] = ep
                except Exception:
                    import traceback
                    traceback.print_exc()
        except Exception:
            import traceback
            traceback.print_exc()

    def _ensure_loaded(self):
        if not self._loaded:
            self._discover_components()
            self._loaded = True

    def get_component_class(self, name: str) -> Type[T]:
        self._ensure_loaded()

        if name in self._components:
            if hasattr(self._components[name], 'load'):
                self._components[name] = self._components[name].load()

            return self._components[name]

        if name in self._builtins:
            if isinstance(self._builtins[name], str):
                module_name, class_name = self._builtins[name].split(":", 1)
                self._builtins[name] = getattr(import_module(module_name), class_name)
            return self._builtins[name]

        if name not in self._components:
            raise ValueError(
                f"Component '{name}' not found in registry for type '{self.component_type}'."
            )

    def create_component(self, config: Any) -> T:
        component_cls_name = getattr(config, f"{self.component_type}_cls")
        component_cls = self.get_component_class(component_cls_name)
        return component_cls(config)
