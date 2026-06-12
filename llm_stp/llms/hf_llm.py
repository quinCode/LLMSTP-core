import gc
import contextlib
import importlib
import os
from dataclasses import dataclass, field
from typing import List, Dict, Union, Tuple

import torch
import huggingface_hub.constants as hf_hub_constants
import transformers.utils.hub as transformers_hub
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import BaseLLMConfig, BaseLLM, LLMGenerateConfig, DTYPE_MAP, release_gpu_resources
from .openai_llm import LLMBackendFatalError
from llm_stp.utils import process_end_eos


def _coerce_bool(value, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    raise ValueError(f"{field_name} must be a boolean, got {value!r}")


def _coerce_optional_int(value, field_name: str):
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an integer, got {value!r}") from exc


def _coerce_optional_float(value, field_name: str):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number, got {value!r}") from exc


@dataclass
class HuggingFaceLLMConfig(BaseLLMConfig):
    llm_type: str = field(default="HuggingFaceLLM")
    model_name: str = field(default=None)
    device_map: str = field(default="auto")  # 设备映射，默认为自动选择
    peft_model_dir: str = field(default=None)
    dtype: str = field(default="auto")
    attn_implementation: str = field(default=None)
    use_cache: bool = field(default=True)
    inference_mode: bool = field(default=True)
    compile_model: bool = field(default=False)
    load_in_8bit: bool = field(default=False)
    load_in_4bit: bool = field(default=False)
    low_cpu_mem_usage: bool = field(default=True)
    max_input_tokens: int = field(default=None)
    artifact_source: str = field(default="huggingface")
    artifact_base_url: str = field(default=None)
    model_cache_dir: str = field(default="./models")
    local_model_dir: str = field(default=None)
    local_files_only: bool = field(default=False)
    revision: str = field(default=None)
    download_timeout_seconds: float = field(default=None)
    modelscope_model_id: str = field(default=None)

    def __post_init__(self):
        for field_name in (
            "use_cache",
            "inference_mode",
            "compile_model",
            "load_in_8bit",
            "load_in_4bit",
            "low_cpu_mem_usage",
            "local_files_only",
        ):
            setattr(self, field_name, _coerce_bool(getattr(self, field_name), field_name))
        self.max_input_tokens = _coerce_optional_int(self.max_input_tokens, "max_input_tokens")
        self.download_timeout_seconds = _coerce_optional_float(
            self.download_timeout_seconds,
            "download_timeout_seconds",
        )
        if self.load_in_8bit and self.load_in_4bit:
            raise ValueError("load_in_8bit and load_in_4bit cannot both be true")
        self.artifact_source = str(self.artifact_source).strip().lower()
        supported_sources = {"huggingface", "hf_mirror", "modelscope", "local"}
        if self.artifact_source not in supported_sources:
            raise ValueError(
                f"unsupported artifact_source {self.artifact_source!r}; "
                f"expected one of {sorted(supported_sources)}"
            )

class HuggingFaceLLM(BaseLLM):
    def __init__(self, config: HuggingFaceLLMConfig):
        super().__init__(config)
        self.hf_config = config
        self.model = None
        self.tokenizer = None

    def _input_max_length(self, config: LLMGenerateConfig):
        return self.hf_config.max_input_tokens or config.max_tokens

    def _generation_context(self):
        if self.hf_config.inference_mode:
            return torch.inference_mode()
        return contextlib.nullcontext()

    def _model_load_kwargs(self):
        kwargs = {
            "device_map": self.hf_config.device_map,
            "dtype": DTYPE_MAP.get(self.hf_config.dtype),
            "low_cpu_mem_usage": self.hf_config.low_cpu_mem_usage,
            **self._artifact_load_kwargs(),
        }
        if self.hf_config.attn_implementation:
            kwargs["attn_implementation"] = self.hf_config.attn_implementation
        if self.hf_config.load_in_8bit:
            kwargs["load_in_8bit"] = True
        if self.hf_config.load_in_4bit:
            kwargs["load_in_4bit"] = True
        return kwargs

    def _artifact_load_kwargs(self):
        local_files_only = self.hf_config.local_files_only
        if self.hf_config.artifact_source in {"local", "modelscope"}:
            local_files_only = True
        return {
            "cache_dir": self.hf_config.model_cache_dir,
            "revision": self.hf_config.revision,
            "local_files_only": local_files_only,
        }

    def _tokenizer_load_kwargs(self):
        return self._artifact_load_kwargs()

    def _artifact_model_path(self):
        if self.hf_config.artifact_source == "local":
            if not self.hf_config.local_model_dir:
                raise ValueError("local_model_dir is required when artifact_source is 'local'")
            return self.hf_config.local_model_dir
        if self.hf_config.artifact_source == "modelscope":
            return self._modelscope_snapshot_path()
        return self._NAME

    def _modelscope_snapshot_path(self):
        downloader = globals().get("snapshot_download")
        if downloader is None:
            try:
                downloader = importlib.import_module("modelscope").snapshot_download
            except (ImportError, AttributeError) as exc:
                raise ValueError(
                    "ModelScope artifact_source requires the optional modelscope package; "
                    "install it with `pip install modelscope`"
                ) from exc

        model_id = self.hf_config.modelscope_model_id or self.hf_config.model_name
        return downloader(
            model_id,
            cache_dir=self.hf_config.model_cache_dir,
            revision=self.hf_config.revision,
        )

    def _activate_artifact_source(self):
        if self.hf_config.artifact_source != "hf_mirror":
            return None
        previous_endpoint = os.environ.get("HF_ENDPOINT")
        mirror_endpoint = (self.hf_config.artifact_base_url or "https://hf-mirror.com").rstrip("/")
        state = {
            "env": previous_endpoint,
            "hf_endpoint": hf_hub_constants.ENDPOINT,
            "hf_template": hf_hub_constants.HUGGINGFACE_CO_URL_TEMPLATE,
            "transformers_endpoint": transformers_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT,
            "transformers_prefix": transformers_hub.HUGGINGFACE_CO_PREFIX,
            "transformers_telemetry": transformers_hub.HUGGINGFACE_CO_EXAMPLES_TELEMETRY,
        }
        os.environ["HF_ENDPOINT"] = mirror_endpoint
        hf_hub_constants.ENDPOINT = mirror_endpoint
        hf_hub_constants.HUGGINGFACE_CO_URL_TEMPLATE = mirror_endpoint + "/{repo_id}/resolve/{revision}/{filename}"
        transformers_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT = mirror_endpoint
        transformers_hub.HUGGINGFACE_CO_PREFIX = mirror_endpoint + "/{model_id}/resolve/{revision}/{filename}"
        transformers_hub.HUGGINGFACE_CO_EXAMPLES_TELEMETRY = mirror_endpoint + "/api/telemetry/examples"
        return state

    def _restore_artifact_source(self, source_state):
        if source_state is None:
            return
        previous_endpoint = source_state["env"]
        if previous_endpoint is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = previous_endpoint
        hf_hub_constants.ENDPOINT = source_state["hf_endpoint"]
        hf_hub_constants.HUGGINGFACE_CO_URL_TEMPLATE = source_state["hf_template"]
        transformers_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT = source_state["transformers_endpoint"]
        transformers_hub.HUGGINGFACE_CO_PREFIX = source_state["transformers_prefix"]
        transformers_hub.HUGGINGFACE_CO_EXAMPLES_TELEMETRY = source_state["transformers_telemetry"]

    def _compile_model_if_configured(self):
        if self.hf_config.compile_model:
            self.model = torch.compile(self.model)

    def _fatal_backend_error(self, error: Exception, *, phase: str):
        return LLMBackendFatalError(
            f"HuggingFace backend error during {phase} for model {self._NAME} "
            f"with artifact source {self.hf_config.artifact_source}: "
            f"{type(error).__name__}: {error}"
        )

    def _is_cuda_oom(self, error: Exception) -> bool:
        return "cuda out of memory" in str(error).lower()

    def _is_fatal_load_error(self, error: Exception) -> bool:
        message = str(error).lower()
        fatal_markers = (
            "no such file or directory",
            "authentication",
            "invalid token",
            "invalid api key",
            "401",
            "403",
            "permission denied",
            "download timeout",
            "timed out",
            "unsupported device_map",
            "unsupported attn_implementation",
            "unsupported dtype",
            "model not found",
            "repository not found",
        )
        return any(marker in message for marker in fatal_markers)

    def generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                 ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        prompt_formatted = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(
            prompt_formatted,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._input_max_length(config)
        ).to(self.model.device)

        input_length = len(inputs["input_ids"][0])

        try:
            with self._generation_context():
                outputs = self.model.generate(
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
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=self.hf_config.use_cache
                )
        except Exception as exc:
            if self._is_cuda_oom(exc):
                release_gpu_resources(self.model, self.tokenizer)
                raise self._fatal_backend_error(exc, phase="generate") from exc
            raise

        outputs_truncated = outputs.sequences[0][input_length:]
        response = self.tokenizer.decode(outputs_truncated, skip_special_tokens=True)
        messages.append({"role": "assistant", "content": response})

        self.update(input_length, len(outputs_truncated), 1)

        if config.logprobs:  # 如果需要返回对数概率
            logprobs = self.extract_logprobs(outputs_truncated, outputs.scores)
            return messages, logprobs

        return messages

    def continual_generate(self, messages: List[Dict[str, str]], config: LLMGenerateConfig
                           ) -> Union[List[Dict[str, str]], Tuple[List[Dict[str, str]], List[float]]]:
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False,
            continue_final_message=True  # 最后一条消息不自动加结束符
        )
        prompt = process_end_eos(prompt, self.tokenizer.eos_token)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self._input_max_length(config)
        ).to(self.model.device)

        try:
            with self._generation_context():
                outputs = self.model.generate(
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
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=self.hf_config.use_cache
                )
        except Exception as exc:
            if self._is_cuda_oom(exc):
                release_gpu_resources(self.model, self.tokenizer)
                raise self._fatal_backend_error(exc, phase="generate") from exc
            raise

        input_length = len(inputs["input_ids"][0])

        outputs_truncated = outputs.sequences[0][input_length:]
        response = self.tokenizer.decode(outputs_truncated, skip_special_tokens=True)

        messages[-1]["content"] += response  # 把生成的新内容拼接到最后一条消息
        self.update(input_length, len(outputs_truncated), 1)

        if config.logprobs:  # 如果需要返回对数概率
            logprobs = self.extract_logprobs(outputs_truncated, outputs.scores)
            return messages, logprobs

        return messages

    def load_model(self):
        source_state = self._activate_artifact_source()
        try:
            if self.hf_config.peft_model_dir:
                peft_config = PeftConfig.from_pretrained(self.hf_config.peft_model_dir)
                self.model = AutoModelForCausalLM.from_pretrained(
                    peft_config.base_model_name_or_path,
                    return_dict=True,
                    **self._model_load_kwargs()
                )
                self.model = PeftModel.from_pretrained(self.model, self.hf_config.peft_model_dir)
                self.model = self.model.merge_and_unload()  # 合并LoRA权重
                self.tokenizer = AutoTokenizer.from_pretrained(peft_config.base_model_name_or_path)
            else:
                artifact_model_path = self._artifact_model_path()
                self.model = AutoModelForCausalLM.from_pretrained(
                    artifact_model_path,
                    token=os.getenv("HF_TOKEN", None),  # 从环境变量中获取 Hugging Face 令牌
                    **self._model_load_kwargs()
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    artifact_model_path,
                    token=os.getenv("HF_TOKEN", None),  # 从环境变量中获取 Hugging Face 令牌
                    **self._tokenizer_load_kwargs()
                )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self._compile_model_if_configured()
            if hasattr(self.model, "eval"):
                self.model.eval()
        except Exception as e:
            if isinstance(e, LLMBackendFatalError):
                raise
            if self._is_cuda_oom(e) or self._is_fatal_load_error(e):
                raise self._fatal_backend_error(e, phase="load_model") from e
            raise ValueError(f"Failed to load model {self.hf_config.model_name}: {e}")
        finally:
            self._restore_artifact_source(source_state)

    def release_model(self):
        try:
            release_gpu_resources(self.model, self.tokenizer)
        except Exception as e:
            raise RuntimeError("Error while releasing model: %s", e)
        finally:
            self.model = None
            self.tokenizer = None
