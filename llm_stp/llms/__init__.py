from .base import BaseLLMConfig, BaseLLM, LLMGenerateConfig
from llm_stp.utils import ComponentRegistry

llm_registry = ComponentRegistry[BaseLLM](
    'llm',
    BaseLLM,
    'llm_stp.llms',
    {
        "HuggingFaceLLM": "llm_stp.llms.hf_llm:HuggingFaceLLM",
        "OllamaLLM": "llm_stp.llms.ollama_llm:OllamaLLM",
        "VLLM": "llm_stp.llms.vllm_llm:VLLM",
        "OpenAILLM": "llm_stp.llms.openai_llm:OpenAILLM",
        "LlamaCppLLM": "llm_stp.llms.llamacpp_llm:LlamaCppLLM",
        "DeepSpeedLLM": "llm_stp.llms.deepspeed_llm:DeepSpeedLLM",
    }
)

llm_config_registry = ComponentRegistry[BaseLLMConfig](
    'llm_config',
    BaseLLMConfig,
    'llm_stp.llm_configs',
    {
        "HuggingFaceLLMConfig": "llm_stp.llms.hf_llm:HuggingFaceLLMConfig",
        "OllamaLLMConfig": "llm_stp.llms.ollama_llm:OllamaLLMConfig",
        "VLLMConfig": "llm_stp.llms.vllm_llm:VLLMConfig",
        "OpenAILLMConfig": "llm_stp.llms.openai_llm:OpenAILLMConfig",
        "LlamaCppLLMConfig": "llm_stp.llms.llamacpp_llm:LlamaCppLLMConfig",
        "DeepSpeedLLMConfig": "llm_stp.llms.deepspeed_llm:DeepSpeedLLMConfig",
    }
)


def create_llm(config: BaseLLMConfig) -> BaseLLM:  # 创建 LLM 实例
    config_class_name = config.__class__.__name__
    if config_class_name.endswith('Config'):
        llm_class_name = config_class_name[:-6]  # 去掉 'Config' 后缀
        try:
            llm_class = llm_registry.get_component_class(llm_class_name)
            return llm_class(config)
        except ValueError as e:
            raise ValueError(f"Failed to create LLM from config '{config_class_name}': {e}")
    raise ValueError(f"Config class name '{config_class_name}' does not end with 'Config'")


LLMs = {}


def __getattr__(name):
    try:
        if name.endswith("Config"):
            return llm_config_registry.get_component_class(name)
        else:
            llm_class = llm_registry.get_component_class(name)
            if name not in LLMs:
                LLMs[name] = llm_class()
            return LLMs[name]
    except ValueError:
        raise AttributeError(f"Module '{__name__}' has no attribute '{name}'")
