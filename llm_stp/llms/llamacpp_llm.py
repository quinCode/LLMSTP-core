from dataclasses import field, dataclass
from typing import List, Dict, Union, Tuple

from llama_cpp import Llama

from . import BaseLLMConfig, BaseLLM, LLMGenerateConfig


@dataclass
class LlamaCppLLMConfig(BaseLLMConfig):
    llm_type: str = field(default="LlamaCppLLM")
    model_name: str = field(default=None)
    file_name: str = field(default=None)
    n_gpu_layers: int = field(default=-1)
    n_ctx: int = field(default=4096)


class LlamaCppLLM(BaseLLM):
    def __init__(self, config: LlamaCppLLMConfig):
        super().__init__(config)
        self.llamacpp_config = config
        self.tokenizer = None
        self.model = None

    def generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                 ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        output = self.model.create_chat_completion(
            messages=messages,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            stop=config.stop,
            seed=config.seed,
            logit_bias=config.logit_bias,
            logprobs=config.logprobs
        )

        response = output["choices"][0]["message"]["content"]
        logprobs = output["choices"][0].get("logprobs", None)

        messages.append({
            "role": "assistant",
            "content": response
        })

        self.update(output["usage"]["prompt_tokens"], output["usage"]["completion_tokens"], 1)

        if config.logprobs:
            return messages, logprobs["token_logprobs"]

        return messages

    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        return self.generate(messages, config)

    def load_model(self):
        try:
            self.model = Llama.from_pretrained(
                repo_id=self.llamacpp_config.model_name,
                filename=self.llamacpp_config.file_name,
                n_gpu_layers=self.llamacpp_config.n_gpu_layers,
                n_ctx=self.llamacpp_config.n_ctx,
                cache_dir="./models",
            )
        except Exception as e:
            raise ValueError(f"Failed to load model {self.llamacpp_config.model_name}: {e}")

    def release_model(self):
        self.model = None
        import gc
        gc.collect()