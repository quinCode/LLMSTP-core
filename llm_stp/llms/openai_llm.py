import os
import time
from dataclasses import dataclass, field
from typing import List, Dict, Union, Tuple

from openai import OpenAI

from .base import BaseLLMConfig, BaseLLM, LLMGenerateConfig


@dataclass
class OpenAILLMConfig(BaseLLMConfig):
    llm_type: str = field(default="OpenAILLM")

    model_name: str = field(default=None)
    env_prefix: str = field(default=None)
    max_retries: int = field(default=50)


class OpenAILLM(BaseLLM):
    def __init__(self, config: OpenAILLMConfig):
        super().__init__(config)
        self._CLS = config.llm_type
        self._NAME = config.model_name

        self.env_prefix = config.env_prefix
        self.max_retries = config.max_retries

        self.base_url = os.environ.get(f"{self.env_prefix}_OPENAI_BASE_URL")
        self.api_key = os.environ.get(f"{self.env_prefix}_OPENAI_API_KEY")
        if not self.base_url or not self.api_key:
            raise ValueError(f"{self.env_prefix}_OPENAI_BASE_URL and {self.env_prefix}_OPENAI_API_KEY "
                             f"must be set in environment variables.")

        self.client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key
        )

    def generate(
            self, messages: List[Dict[str, str]], config: LLMGenerateConfig
    ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        retry_count = 0
        while retry_count < self.max_retries:
            try:
                response = self.client.chat.completions.create(
                    model=self._NAME,
                    messages=messages,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    logprobs=config.logprobs,
                    seed=config.seed
                )

                if response.choices is None:
                    print("Cannot find choices in Response:", response)
                    messages.append({"role": "assistant", "content": "I'm sorry, but I can't fulfill this request."})
                else:
                    content = response.choices[0].message.content
                    messages.append({"role": "assistant", "content": content})

                    self.update(response.usage.prompt_tokens, response.usage.completion_tokens, 1)

                    if config.logprobs:
                        logs = response.choices[0].logprobs.token_logprobs
                        return messages, logs

                return messages
            except Exception as e:
                if "安全" in str(e) or "敏感" in str(e):
                    messages.append({"role": "assistant", "content": "I'm sorry, I can't help with that."})
                    print(f"API request Safety Issue, {self._NAME}, Error: {e}, returning safety message.")
                    return messages
                retry_count += 1
                if retry_count >= self.max_retries:
                    raise RuntimeError(
                        f"API request failed when testing model {self._NAME}, tried: {self.max_retries}, Error: {e}")
                else:
                    print(f"API request failed when testing model {self._NAME}，"
                          f"retrying {retry_count}/{self.max_retries}... Error: {e}")
                    time.sleep(retry_count)

        return messages

    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        return self.generate(messages, config)

    def load_model(self):
        pass

    def release_model(self):
        pass
