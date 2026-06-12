import abc
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict

from llm_stp.llms import create_llm
from llm_stp.llms.base import LLMGenerateConfig, BaseLLMConfig


@dataclass
class BaseDefenderConfig(abc.ABC):
    defender_cls: str = field(default=None)
    defender_name: str = field(default=None)
    target_llm_config: BaseLLMConfig = field(default_factory=BaseLLMConfig)
    target_llm_gen_config: LLMGenerateConfig = field(default=None)


class BaseDefender(abc.ABC):
    def __init__(self, config: BaseDefenderConfig):
        self._CLS = config.defender_cls
        self._NAME = config.defender_name
        self.target_llm = create_llm(config.target_llm_config)
        self._target_llm_gen_config = config.target_llm_gen_config

    def iter_llms(self):
        return iter((self.target_llm,))

    def defense(self, messages: List[Dict[str, str]] = None) -> List[Dict[str, str]]:
        return self.target_llm.generate(messages, self._target_llm_gen_config)
