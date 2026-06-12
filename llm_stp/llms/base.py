import abc
from dataclasses import dataclass, field
from typing import Tuple, Union, List, Dict, Any

import gc

import torch


# 共享的 dtype 映射表，供所有 LLM 后端使用
DTYPE_MAP = {
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
    'half': torch.half,
    'float32': torch.float32,
    'auto': 'auto',
}


def release_gpu_resources(model, tokenizer):
    """释放 GPU 资源的通用清理函数，供 HF/DeepSpeed 后端复用。"""
    if model is not None:
        try:
            from accelerate.hooks import remove_hook_from_module
            remove_hook_from_module(model)
        except Exception:
            pass

        try:
            model.to("cpu")
        except Exception:
            pass

    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

        for i in range(torch.cuda.device_count()):
            try:
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
            except Exception:
                pass

        if hasattr(torch.cuda, "ipc_collect"):
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass


@dataclass
class LLMGenerateConfig:
    max_tokens: int = field(default=None)  # 最大生成令牌数
    temperature: float = field(default=1.0)  # 控制文本生成的随机性。较高值会使输出更随机，而较低值会使输出更确定。
    logprobs: bool = field(default=False)  # 是否返回生成令牌的对数概率
    seed: int = field(default=None)  # 随机种子，用于控制生成的随机性
    top_p: float = field(default=0.9)  # 控制生成文本的多样性。较高值会允许更多的令牌被选中，而较低值会限制选择范围。
    stop: list = field(default=None)  # 停止生成的标记列表
    n: int = field(default=1)  # 生成的候选文本数量
    logit_bias: dict = field(default=None)  # 对特定令牌的偏置调整。可以用来增加或减少某些令牌的生成概率。
    # stream: bool = field(default=False)  # 是否使用流式输出，流式输出可以逐步接收生成的文本，而不是等待全部生成完成。


@dataclass
class BaseLLMConfig:
    llm_type: str = field(default=None)  # LLM 类型
    model_name: str = field(default=None)  # 模型名称
    model_prepare: Dict[str, Any] = field(default=None)


class BaseLLM(abc.ABC):
    def __init__(self, config: BaseLLMConfig):
        self._CLS = config.llm_type
        self._NAME = config.model_name

        self.prompt_tokens = 0  # 记录提示令牌数
        self.completion_tokens = 0  # 记录生成令牌数
        self.num_requires = 0  # 记录需要的令牌数

    @abc.abstractmethod
    def generate(
            self, messages: List[Dict[str, str]], config: LLMGenerateConfig
    ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:  # 返回生成的消息列表或包含消息和对数概率的元组
        pass

    @abc.abstractmethod
    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        # 移除格式化提示中的EOS令牌。
        pass

    @abc.abstractmethod
    def load_model(self):
        # 加载 LLM 的资源
        pass

    @abc.abstractmethod
    def release_model(self):
        # 释放 LLM 的资源
        pass

    def reset(self):  # 重置 LLM 的状态
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.num_requires = 0

    def update(self, prompt_tokens, completion_tokens, num_requires):  # 更新 LLM 的状态
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.num_requires += num_requires

    @staticmethod
    def extract_logprobs(outputs_truncated, scores):
        """从生成输出中提取对数概率。"""
        logprobs = []
        for token_id, score in zip(outputs_truncated, scores):
            logprob = torch.log_softmax(score, dim=-1)
            logprobs.append(float(logprob[0, token_id]))
        return logprobs
