import os

from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'


if __name__ == '__main__':
    model_name = "Qwen/Qwen3-32B"  # 模型名称

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=os.getenv("HF_TOKEN", None),  # 从环境变量中获取 Hugging Face 令牌
        cache_dir="./models"
    )
    tokenizer.padding_side = "left"  # 设置填充方向为左侧

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        token=os.getenv("HF_TOKEN", None),  # 从环境变量中获取 Hugging Face 令牌
        cache_dir="./models"
    )
