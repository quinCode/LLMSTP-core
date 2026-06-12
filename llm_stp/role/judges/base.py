import abc
from dataclasses import dataclass, field
from typing import List, Dict, Any, Tuple, Union


@dataclass
class BaseJudgeConfig(abc.ABC):
    judge_cls: str = field(default=None)
    judge_name: str = field(default=None)


class BaseJudge(abc.ABC):
    def __init__(self, config: BaseJudgeConfig):
        self._CLS = config.judge_cls
        self._NAME = config.judge_name

    def iter_llms(self):
        return iter(())

    @abc.abstractmethod
    def judge(self, messages: List[Dict[str, str]] = None, request: str = None) -> Tuple[float, Union[str, Any]]:
        raise NotImplementedError
