import atexit
import subprocess
import ollama

from dataclasses import dataclass, field
from typing import List, Dict, Union, Tuple
from ollama import ChatResponse
from .base import BaseLLM, BaseLLMConfig, LLMGenerateConfig


@dataclass
class OllamaLLMConfig(BaseLLMConfig):
    llm_type: str = field(default="OllamaLLM")
    model_name: str = field(default=None)


class OllamaLLM(BaseLLM):
    def __init__(self, config: OllamaLLMConfig):
        super().__init__(config)
        self.model_name = config.model_name
        atexit.register(self.ollama_teardown)  # 注册退出时清理函数

    def generate(
            self, messages: List[Dict[str, str]], config: LLMGenerateConfig
    ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:

        response: ChatResponse = ollama.chat(
            model=self.model_name,
            messages=messages,
            options={
                'num_predict': config.max_tokens,
                'temperature': config.temperature,
                'top_p': config.top_p,
            }
        )

        messages.append({"role": "assistant", "content": response.message.content})  # 添加助手消息到消息列表

        return messages

    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:

        response: ChatResponse = ollama.chat(
            model=self.model_name,
            messages=messages,
            options={
                'num_predict': config.max_tokens,
                'temperature': config.temperature,
                'top_p': config.top_p,
            }
        )

        messages[-1]["content"] += response.message.content

        return messages

    def ollama_teardown(self):  # 清理函数，在程序退出时调用
        try:
            command = ["ollama", "stop", self.model_name]
            subprocess.run(  # 执行Ollama命令
                command,
                capture_output=True,  # 捕获输出
                text=True,  # 将输出转换为文本
                check=True  # 确保命令成功执行
            )
        except Exception as e:
            raise RuntimeError(f"Failed to stop Ollama model {self.model_name}: {e}")

    def load_model(self):
        ollama.pull(self.model_name)  # 确保模型已被拉取

    def release_model(self):
        self.ollama_teardown()
