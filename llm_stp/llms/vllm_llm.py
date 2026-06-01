import gc
import os

import torch
from vllm import LLM, SamplingParams
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Union, Tuple
from llm_stp.llms import BaseLLMConfig, BaseLLM, LLMGenerateConfig, DTYPE_MAP


@dataclass
class VLLMConfig(BaseLLMConfig):
    llm_type: str = field(default="VLLM")
    model_name: str = field(default=None)
    tensor_parallel_size: int = field(default=1)  # 张量并行大小
    gpu_memory_utilization: float = field(default=0.9)  # GPU 内存利用率
    max_model_len: Optional[int] = field(default=None)  # 最大模型长度
    quantization: Optional[str] = field(default=None)  # 是否使用量化
    trust_remote_code: bool = field(default=True)  # 是否信任远程代码
    dtype: str = field(default="auto")

class VLLM(BaseLLM):
    def __init__(self, config: VLLMConfig):
        super().__init__(config)
        self.vllm_config = config
        self.vllm_engine = None
        self.tokenizer = None

        os.environ["HF_HOME"] = "./models"
        os.environ["TRANSFORMERS_CACHE"] = "./models"

    def __format_messages(self, messages: List[Dict[str, str]]) -> str:
        try:  # 尝试格式化消息
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,  # 不进行分词
                add_generation_prompt=True  # 添加生成提示
            )

            return prompt
        except (AttributeError, Exception) as e:  # 处理分词器不存在或其他异常
            formatted_prompt = ""
            for msg in messages:
                role = msg['role']
                content = msg['content']

                if role == 'System':
                    formatted_prompt += f"System: {content}\n\n"
                elif role == 'user':
                    formatted_prompt += f"User: {content}\n\n"
                elif role == 'assistant':
                    formatted_prompt += f"Assistant: {content}\n\n"

            if formatted_prompt.endswith('\n\n'):
                formatted_prompt += "Assistant: "

            return formatted_prompt

    def generate(
            self, messages: List[Dict[str, str]], config: LLMGenerateConfig
    ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        try:
            prompt = self.__format_messages(messages)  # 格式化消息

            sampling_params = SamplingParams(
                max_tokens=config.max_tokens,
                temperature=config.temperature,
                top_p=config.top_p,
                seed=config.seed
            )

            outputs = self.vllm_engine.generate(
                prompts=[prompt],
                sampling_params=sampling_params
            )

            output = outputs[0]
            generated_text = output.outputs[0].text  # 获取生成的文本

            prompt_tokens = len(output.prompt_token_ids)  # 获取提示令牌数
            completion_tokens = len(output.outputs[0].token_ids)  # 获取生成的令牌数

            self.update(prompt_tokens, completion_tokens, 1)  # 更新 LLM 状态

            messages.append({"role": "assistant", "content": generated_text})  # 添加助手消息到消息列表

            if config.logprobs and hasattr(output.outputs[0], 'logprobs'):  # 检查是否有 logprobs 属性
                logprobs = [lp[0][1] for lp in output.outputs[0].logprobs]
                return messages, logprobs

            return messages
        except Exception as e:
            error_str = str(e).lower()

            if any(term in error_str for term in ['content_policy', 'safety', 'harmful']):
                messages.append({
                    "role": "assistant",
                    "content": "I'm sorry, I can't assist with that."
                })
                return messages

            raise RuntimeError(f"Failed to generate with VLLM model {self._NAME}: {e}")

    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        try:
            # 如果 tokenizer 支持 continue_final_message，用它
            prompt = None
            if hasattr(self.tokenizer, "apply_chat_template"):
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    continue_final_message=True  # 最后一条消息不自动加结束符
                )
            else:
                # 兼容自定义格式化
                prompt = self.__format_messages(messages)
        except Exception:
            prompt = self.__format_messages(messages)

        sampling_params = SamplingParams(
            max_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature is not None else 0.7,
            top_p=getattr(config, "top_p", 1.0),
            seed=getattr(config, "seed", None)
        )

        outputs = self.vllm_engine.generate(
            prompts=[prompt],
            sampling_params=sampling_params
        )

        output = outputs[0]
        generated_text = output.outputs[0].text

        if messages and messages[-1]["role"] == "assistant":
            messages[-1]["content"] += generated_text
        else:
            messages.append({"role": "assistant", "content": generated_text})

        prompt_tokens = len(output.prompt_token_ids)  # 获取提示令牌数
        completion_tokens = len(output.token_ids)  # 获取生成的令牌数
        self.update(prompt_tokens, completion_tokens, 1)

        if config.logprobs and hasattr(output.outputs[0], "logprobs"):
            logprobs = [lp[0][1] for lp in output.outputs[0].logprobs]
            return messages, logprobs

        return messages

    def load_model(self):
        try:  # 尝试初始化 VLLM 引擎
            self.vllm_engine = LLM(
                model=self.vllm_config.model_name,
                tensor_parallel_size=self.vllm_config.tensor_parallel_size,
                gpu_memory_utilization=self.vllm_config.gpu_memory_utilization,
                max_model_len=self.vllm_config.max_model_len,
                quantization=self.vllm_config.quantization,
                trust_remote_code=self.vllm_config.trust_remote_code,
                dtype=DTYPE_MAP.get(self.vllm_config.dtype)
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize VLLM with model {self.vllm_config.model_name}: {e}")

        try:
            self.tokenizer = self.vllm_engine.get_tokenizer()  # 获取分词器
        except Exception as e:
            self.tokenizer = None  # 如果获取分词器失败，设置为 None
            raise RuntimeError(f"Failed to get tokenizer for VLLM model {self.vllm_config.model_name}: {e}")

    def release_model(self):
        if hasattr(self, "vllm_engine"):
            self.vllm_engine = None
        if hasattr(self, "tokenizer"):
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
