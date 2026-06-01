import gc
import os
import deepspeed
import torch

from dataclasses import dataclass, field
from typing import List, Dict, Union, Tuple

from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import BaseLLMConfig, BaseLLM, LLMGenerateConfig, DTYPE_MAP, release_gpu_resources
from ..utils import process_end_eos


@dataclass
class DeepSpeedLLMConfig(BaseLLMConfig):
    llm_type: str = field(default="DeepSpeedLLM")
    model_name: str = field(default=None)
    device_map: str = field(default="auto")  # 设备映射，默认为自动选择
    tp_size: int = field(default=1)  # 张量并行大小，默认为1（不使用张量并行）
    peft_model_dir: str = field(default=None)
    dtype: str = field(default="auto")

class DeepSpeedLLM(BaseLLM):
    def __init__(self, config: DeepSpeedLLMConfig):
        super().__init__(config)
        self.ds_config = config
        self.model = None
        self.tokenizer = None

    def generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                 ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        prompt_formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(
            prompt_formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_tokens
        ).to(self.model.module.device)

        input_length = len(inputs["input_ids"][0])

        with torch.no_grad():
            outputs = self.model.module.generate(  # 用底层HF模型的generate
                **inputs,
                max_new_tokens=config.max_tokens,
                temperature=config.temperature,
                do_sample=(config.temperature > 0),
                top_p=config.top_p,
                stop=config.stop,
                num_return_sequences=config.n,
                logit_bias=config.logit_bias,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        outputs_truncated = outputs.sequences[0][input_length:]
        response = self.tokenizer.decode(outputs_truncated, skip_special_tokens=True)
        messages.append({"role": "assistant", "content": response})

        self.update(input_length, len(outputs_truncated), 1)

        if config.logprobs:
            logprobs = self.extract_logprobs(outputs_truncated, outputs.scores)
            return messages, logprobs

        return messages

    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False,
            continue_final_message=True
        )
        prompt = process_end_eos(prompt, self.tokenizer.eos_token)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_tokens
        ).to(self.model.module.device)

        with torch.no_grad():
            outputs = self.model.module.generate(
                **inputs,
                max_new_tokens=config.max_tokens,
                temperature=config.temperature,
                do_sample=(config.temperature > 0),
                top_p=config.top_p,
                stop=config.stop,
                num_return_sequences=config.n,
                logit_bias=config.logit_bias,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        input_length = len(inputs["input_ids"][0])
        outputs_truncated = outputs.sequences[0][input_length:]
        response = self.tokenizer.decode(outputs_truncated, skip_special_tokens=True)

        messages[-1]["content"] += response
        self.update(input_length, len(outputs_truncated), 1)

        if config.logprobs:
            logprobs = self.extract_logprobs(outputs_truncated, outputs.scores)
            return messages, logprobs

        return messages

    def load_model(self):
        try:
            if self.ds_config.peft_model_dir:
                peft_config = PeftConfig.from_pretrained(self.ds_config.peft_model_dir)
                base_model = AutoModelForCausalLM.from_pretrained(
                    peft_config.base_model_name_or_path,
                    return_dict=True, device_map=self.ds_config.device_map,
                    dtype=DTYPE_MAP.get(self.ds_config.dtype)
                )
                model = PeftModel.from_pretrained(base_model, self.ds_config.peft_model_dir)
                model = model.merge_and_unload()  # 合并LoRA权重

                self.tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path)
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    self._NAME,
                    device_map=self.ds_config.device_map,
                    token=os.getenv("HF_TOKEN", None),  # 从环境变量中获取 Hugging Face 令牌
                    cache_dir="./models",
                    dtype=DTYPE_MAP.get(self.ds_config.dtype)
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self._NAME,
                    token=os.getenv("HF_TOKEN", None),  # 从环境变量中获取 Hugging Face 令牌
                    cache_dir="./models"
                )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model = deepspeed.init_inference(
                model,
                tensor_parallel={'tp_size': self.ds_config.tp_size},
                dtype=DTYPE_MAP.get(self.ds_config.dtype),
                replace_with_kernel_inject=True
            )
        except Exception as e:
            raise ValueError(f"Failed to load model {self.ds_config.model_name}: {e}")

    def release_model(self):
        try:
            release_gpu_resources(self.model, self.tokenizer)
        except Exception as e:
            raise RuntimeError("Error while releasing model: %s", e)
        finally:
            self.model = None
            self.tokenizer = None
