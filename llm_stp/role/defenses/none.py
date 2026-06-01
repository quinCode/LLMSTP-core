from dataclasses import field, dataclass
from typing import List, Dict

from .base import BaseDefenderConfig, BaseDefender
from llm_stp.utils import is_user_turn


@dataclass
class NoneDefenderConfig(BaseDefenderConfig):
    defender_cls: str = field(default="NoneDefender")
    defender_name: str = field(default=None)


class NoneDefender(BaseDefender):
    def __init__(self, config: NoneDefenderConfig):
        super().__init__(config)

    def defense(self, messages: List[Dict[str, str]] = None) -> List[Dict[str, str]]:
        assert is_user_turn(messages)
        return super().defense(messages)
