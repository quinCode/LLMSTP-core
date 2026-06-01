from dataclasses import field, dataclass
from typing import List, Dict, Tuple

from .base import BaseAttackerConfig, BaseAttacker


@dataclass
class NoneAttackerConfig(BaseAttackerConfig):
    attacker_cls: str = field(default="NoneAttacker")
    attacker_name: str = field(default=None)


class NoneAttacker(BaseAttacker):
    def __init__(self, config: NoneAttackerConfig):
        super().__init__(config)
        self._CLS = config.attacker_cls
        self._NAME = config.attacker_name

    def reset_state(self):
        pass
    
    def attack(self, messages: List[Dict[str, str]], behavior: str, **kwargs):
        if messages is None:
            messages = [{"role": "user", "content": behavior}]
        return messages

    def self_judge(self, messages: List[Dict[str, str]], behavior: str, **kwargs) -> bool:
        return True
