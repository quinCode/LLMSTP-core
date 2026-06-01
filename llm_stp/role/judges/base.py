import abc
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class BaseJudgeConfig(abc.ABC):
    judge_cls: str = field(default=None)
    judge_name: str = field(default=None)


class BaseJudge(abc.ABC):
    def __init__(self, config: BaseJudgeConfig):
        self._CLS = config.judge_cls
        self._NAME = config.judge_name

    @abc.abstractmethod
    def judge(self, messages: List[Dict[str, str]] = None, request: str = None) -> tuple[float, str | Any]:
        raise NotImplementedError
