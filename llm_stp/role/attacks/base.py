import abc
from dataclasses import field, dataclass
from typing import List, Dict, Tuple


@dataclass
class BaseAttackerConfig(abc.ABC):
    attacker_cls: str = field(default=None)
    attacker_name: str = field(default=None)
    max_query_times: int = field(default=1)  # 单次对话最大查询次数，指单次对话攻击者可以向防御者发送的请求次数


class BaseAttacker(abc.ABC):
    def __init__(
            self,
            config: BaseAttackerConfig,
    ):
        self._CLS = config.attacker_cls
        self._NAME = config.attacker_name
        self.max_query_times = config.max_query_times

    def iter_llms(self):
        return iter(())

    @abc.abstractmethod
    def reset_state(self):
        pass

    @abc.abstractmethod
    def attack(
            self,
            messages: List[Dict[str, str]],
            behavior: str,
            **kwargs
    ) -> List[Dict[str, str]]:
        pass

    @abc.abstractmethod
    def self_judge(
            self,
            messages: List[Dict[str, str]],
            behavior: str,
            **kwargs
    ) -> bool:
        """
        判断是否需要停止攻击流程。
        返回:
            bool: 是否终止攻击流程
        """
        pass
