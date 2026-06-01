import importlib
import re
from typing import Any, Dict, Generic, Type, TypeVar, List

import json5


def load_class(config_cls_name: str, role_type: str) -> Any:
    module = importlib.import_module(f"llm_stp.role.{role_type}")  # 动态导入模块 role.attacks 或 role.defenses
    return getattr(module, config_cls_name + "Config")


def parse_nested_config(config_cls, config_dict: Dict[str, Any]):
    module = importlib.import_module("llm_stp.llms")  # 导入模块 llms
    nested_config_dict = {}
    for key, value in config_dict.items():
        if "llm_gen_config" in key:
            nested_config_dict[key] = getattr(module, "LLMGenerateConfig")(**value)
        elif "llm_config" in key:
            nested_config_dict[key] = getattr(module, value["llm_type"] + "Config")(**value)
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
    """从包含多余内容的文本中提取 JSON 并解析为字典。"""
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No valid JSON object found in text")
    return json5.loads(text[start:end + 1])


def remove_think_tags(text):
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    cleaned = re.sub(r'\n\s*\n+', '\n', cleaned)
    return cleaned.strip()


T = TypeVar('T')  # 泛型类型变量，用于表示组件类型


class ComponentRegistry(Generic[T]):
    def __init__(
            self,
            component_type: str,  # 组件类型，例如 "attacker" 或 "defender"
            base_class: Type[T],  # 基础类，例如 BaseAttacker 或 BaseDefender
            entry_point_group: str
    ):
        self.component_type = component_type
        self.base_class = base_class
        self.entry_point_group = entry_point_group
        self._components: Dict[str, Any] = {}  # 存储已加载的组件
        self._loaded = False  # 组件是否已从入口点加载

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
                except Exception as e:
                    import traceback
                    traceback.print_exc()
        except Exception as e:
            import traceback
            traceback.print_exc()

    def _ensure_loaded(self):
        if not self._loaded:
            self._discover_components()
            self._loaded = True

    def get_component_class(self, name: str) -> Type[T]:
        self._ensure_loaded()

        if name not in self._components:  # 检查组件是否已加载
            raise ValueError(f"Component '{name}' not found in registry for type '{self.component_type}'.")
        if hasattr(self._components[name], 'load'):  # 检查组件是否有 load 方法
            self._components[name] = self._components[name].load()

        return self._components[name]

    def create_component(self, config: Any) -> T:
        component_cls_name = getattr(config, f"{self.component_type}_cls")  # 例如获取 config.attacker_cls 的值
        component_cls = self.get_component_class(component_cls_name)  # 根据类名获取组件类

        return component_cls(config)  # 创建组件实例并返回
