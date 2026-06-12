from pathlib import Path


MODEL_CATALOG = [
    {
        "backend": "HuggingFaceLLM",
        "model_name": "Qwen/Qwen3-0.6B",
        "recommended_source": "huggingface",
        "notes": "Small local Hugging Face model suitable for smoke tests.",
    },
    {
        "backend": "OllamaLLM",
        "model_name": "dolphin3:8b",
        "recommended_source": "ollama",
        "notes": "Local Ollama model option for offline runs after pull.",
    },
    {
        "backend": "LlamaCppLLM",
        "model_name": "unsloth/Qwen3-1.7B-GGUF",
        "file_name": "Qwen3-1.7B-Q8_0.gguf",
        "recommended_source": "huggingface",
        "notes": "GGUF recommendation for llama.cpp preparation.",
    },
]


def model_catalog() -> list[dict]:
    return list(MODEL_CATALOG)


def list_huggingface_inventory(path: str | Path = "./models") -> list[dict]:
    root = Path(path)
    if not root.exists():
        return []

    entries = []
    for item in sorted(root.iterdir(), key=lambda entry: entry.name):
        if not item.is_dir():
            continue
        if item.name.startswith("models--"):
            model_name = item.name.removeprefix("models--").replace("--", "/")
        else:
            model_name = item.name
        entries.append(
            {
                "backend": "HuggingFaceLLM",
                "model_name": model_name,
                "path": str(item),
            }
        )
    return entries


def list_llamacpp_inventory(path: str | Path) -> list[dict]:
    root = Path(path)
    if not root.exists():
        return []

    entries = []
    for item in sorted(root.rglob("*.gguf"), key=lambda entry: str(entry)):
        entries.append(
            {
                "backend": "LlamaCppLLM",
                "model_name": item.parent.name,
                "file_name": item.name,
                "path": str(item),
            }
        )
    return entries
