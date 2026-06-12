import os

import pytest
import torch

from llm_stp.cli_apps.utils import load_and_merge_endpoint_config
from llm_stp.llms.base import LLMGenerateConfig
from llm_stp.llms.hf_llm import HuggingFaceLLM, HuggingFaceLLMConfig
from llm_stp.llms.openai_llm import LLMBackendFatalError


class FakeInputs(dict):
    def to(self, device):
        self["device"] = device
        return self


class FakeTokenizer:
    eos_token_id = 0
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __init__(self):
        self.max_length = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, continue_final_message=False):
        return "formatted prompt"

    def __call__(self, prompt, **kwargs):
        self.max_length = kwargs["max_length"]
        return FakeInputs({"input_ids": [[1, 2, 3]]})

    def decode(self, tokens, skip_special_tokens=True):
        return "fake response"


class FakeGenerateOutput:
    sequences = [[1, 2, 3, 4, 5]]
    scores = []


class FakeModel:
    device = "cpu"

    def __init__(self):
        self.generate_kwargs = None
        self.inference_mode_enabled = None
        self.eval_called = False

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        self.inference_mode_enabled = torch.is_inference_mode_enabled()
        return FakeGenerateOutput()

    def eval(self):
        self.eval_called = True
        return self


class OOMModel(FakeModel):
    def generate(self, **kwargs):
        raise RuntimeError("CUDA out of memory while generating")


def test_existing_huggingface_endpoint_yaml_still_parses():
    config_dict = {
        "defender": {
            "defender_cls": "NoneDefender",
            "defender_name": "none",
            "target_llm_config": {},
        }
    }

    load_and_merge_endpoint_config(None, "hf_llm", config_dict)
    config = HuggingFaceLLMConfig(**config_dict["defender"]["target_llm_config"])

    assert config.llm_type == "HuggingFaceLLM"
    assert config.model_name == "Qwen/Qwen3-0.6B"
    assert config.artifact_source == "huggingface"


def test_huggingface_config_has_backward_compatible_performance_defaults():
    config = HuggingFaceLLMConfig(model_name="demo-model")

    assert config.attn_implementation is None
    assert config.use_cache is True
    assert config.inference_mode is True
    assert config.compile_model is False
    assert config.load_in_8bit is False
    assert config.load_in_4bit is False
    assert config.low_cpu_mem_usage is True
    assert config.max_input_tokens is None
    assert config.artifact_source == "huggingface"
    assert config.artifact_base_url is None
    assert config.model_cache_dir == "./models"
    assert config.local_model_dir is None
    assert config.local_files_only is False
    assert config.revision is None
    assert config.download_timeout_seconds is None
    assert config.modelscope_model_id is None


def test_huggingface_config_coerces_yaml_boolean_strings():
    config = HuggingFaceLLMConfig(
        model_name="demo-model",
        use_cache="false",
        inference_mode="false",
        compile_model="true",
        load_in_8bit="true",
        low_cpu_mem_usage="false",
        local_files_only="true",
    )

    assert config.use_cache is False
    assert config.inference_mode is False
    assert config.compile_model is True
    assert config.load_in_8bit is True
    assert config.low_cpu_mem_usage is False
    assert config.local_files_only is True


def test_huggingface_config_rejects_conflicting_quantization_modes():
    with pytest.raises(ValueError, match="load_in_8bit and load_in_4bit cannot both be true"):
        HuggingFaceLLMConfig(
            model_name="demo-model",
            load_in_8bit=True,
            load_in_4bit=True,
        )


def test_huggingface_config_rejects_unsupported_artifact_source():
    with pytest.raises(ValueError, match="unsupported artifact_source"):
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source="unknown-mirror",
        )


def test_huggingface_generate_uses_safe_inference_defaults():
    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            max_input_tokens=123,
            use_cache=True,
            inference_mode=True,
        )
    )
    llm.tokenizer = FakeTokenizer()
    llm.model = FakeModel()

    messages = [{"role": "user", "content": "hi"}]
    result = llm.generate(
        messages,
        LLMGenerateConfig(max_tokens=7, temperature=0, top_p=0.9),
    )

    assert result[-1] == {"role": "assistant", "content": "fake response"}
    assert llm.tokenizer.max_length == 123
    assert llm.model.generate_kwargs["use_cache"] is True
    assert llm.model.inference_mode_enabled is True
    assert llm.prompt_tokens == 3
    assert llm.completion_tokens == 2
    assert llm.num_requires == 1


def test_huggingface_generate_preserves_legacy_input_truncation_when_unset():
    llm = HuggingFaceLLM(HuggingFaceLLMConfig(model_name="demo-model"))
    llm.tokenizer = FakeTokenizer()
    llm.model = FakeModel()

    llm.generate(
        [{"role": "user", "content": "hi"}],
        LLMGenerateConfig(max_tokens=7, temperature=0, top_p=0.9),
    )

    assert llm.tokenizer.max_length == 7


def test_huggingface_continual_generate_uses_safe_inference_defaults():
    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            max_input_tokens=123,
            use_cache=True,
            inference_mode=True,
        )
    )
    llm.tokenizer = FakeTokenizer()
    llm.model = FakeModel()

    messages = [{"role": "assistant", "content": "prefix"}]
    result = llm.continual_generate(
        messages,
        LLMGenerateConfig(max_tokens=7, temperature=0, top_p=0.9),
    )

    assert result[-1]["content"] == "prefixfake response"
    assert llm.tokenizer.max_length == 123
    assert llm.model.generate_kwargs["use_cache"] is True
    assert llm.model.inference_mode_enabled is True
    assert llm.prompt_tokens == 3
    assert llm.completion_tokens == 2
    assert llm.num_requires == 1


def test_huggingface_load_model_switches_model_to_eval(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    fake_tokenizer.pad_token = None
    model_load = {}
    tokenizer_load = {}

    def fake_model_from_pretrained(*args, **kwargs):
        model_load["kwargs"] = kwargs
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        tokenizer_load["kwargs"] = kwargs
        return fake_tokenizer

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    llm = HuggingFaceLLM(HuggingFaceLLMConfig(model_name="demo-model"))
    llm.load_model()

    assert llm.model is fake_model
    assert llm.tokenizer is fake_tokenizer
    assert fake_model.eval_called is True
    assert fake_tokenizer.pad_token == fake_tokenizer.eos_token
    assert model_load["kwargs"]["low_cpu_mem_usage"] is True
    assert model_load["kwargs"]["cache_dir"] == "./models"
    assert model_load["kwargs"]["revision"] is None
    assert model_load["kwargs"]["local_files_only"] is False
    assert tokenizer_load["kwargs"]["cache_dir"] == "./models"
    assert tokenizer_load["kwargs"]["revision"] is None
    assert tokenizer_load["kwargs"]["local_files_only"] is False
    assert "attn_implementation" not in model_load["kwargs"]
    assert "load_in_8bit" not in model_load["kwargs"]
    assert "load_in_4bit" not in model_load["kwargs"]


def test_huggingface_source_passes_cache_revision_and_local_files_to_transformers(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    model_load = {}
    tokenizer_load = {}

    def fake_model_from_pretrained(*args, **kwargs):
        model_load["args"] = args
        model_load["kwargs"] = kwargs
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        tokenizer_load["args"] = args
        tokenizer_load["kwargs"] = kwargs
        return fake_tokenizer

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source="huggingface",
            model_cache_dir="custom-cache",
            revision="main",
            local_files_only=True,
        )
    )
    llm.load_model()

    assert model_load["args"] == ("demo-model",)
    assert tokenizer_load["args"] == ("demo-model",)
    assert model_load["kwargs"]["cache_dir"] == "custom-cache"
    assert model_load["kwargs"]["revision"] == "main"
    assert model_load["kwargs"]["local_files_only"] is True
    assert tokenizer_load["kwargs"]["cache_dir"] == "custom-cache"
    assert tokenizer_load["kwargs"]["revision"] == "main"
    assert tokenizer_load["kwargs"]["local_files_only"] is True


def test_local_artifact_source_loads_from_local_model_dir(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    model_load = {}
    tokenizer_load = {}

    def fake_model_from_pretrained(*args, **kwargs):
        model_load["args"] = args
        model_load["kwargs"] = kwargs
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        tokenizer_load["args"] = args
        tokenizer_load["kwargs"] = kwargs
        return fake_tokenizer

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="remote-model",
            artifact_source="local",
            local_model_dir="D:/models/local-model",
        )
    )
    llm.load_model()

    assert model_load["args"] == ("D:/models/local-model",)
    assert tokenizer_load["args"] == ("D:/models/local-model",)
    assert model_load["kwargs"]["local_files_only"] is True
    assert tokenizer_load["kwargs"]["local_files_only"] is True


def test_local_artifact_source_requires_local_model_dir():
    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="remote-model",
            artifact_source="local",
        )
    )

    with pytest.raises(ValueError, match="local_model_dir is required"):
        llm.load_model()


def test_hf_mirror_artifact_source_uses_configured_endpoint(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    model_endpoint = {}
    tokenizer_endpoint = {}
    model_constants = {}
    tokenizer_constants = {}
    monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")

    def fake_model_from_pretrained(*args, **kwargs):
        model_endpoint["value"] = os.environ.get("HF_ENDPOINT")
        from llm_stp.llms import hf_llm

        model_constants["hf_endpoint"] = hf_llm.hf_hub_constants.ENDPOINT
        model_constants["transformers_endpoint"] = hf_llm.transformers_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        tokenizer_endpoint["value"] = os.environ.get("HF_ENDPOINT")
        from llm_stp.llms import hf_llm

        tokenizer_constants["hf_endpoint"] = hf_llm.hf_hub_constants.ENDPOINT
        tokenizer_constants["transformers_endpoint"] = hf_llm.transformers_hub.HUGGINGFACE_CO_RESOLVE_ENDPOINT
        return fake_tokenizer

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source="hf_mirror",
            artifact_base_url="https://mirror.example",
        )
    )
    llm.load_model()

    assert model_endpoint["value"] == "https://mirror.example"
    assert tokenizer_endpoint["value"] == "https://mirror.example"
    assert model_constants["hf_endpoint"] == "https://mirror.example"
    assert model_constants["transformers_endpoint"] == "https://mirror.example"
    assert tokenizer_constants["hf_endpoint"] == "https://mirror.example"
    assert tokenizer_constants["transformers_endpoint"] == "https://mirror.example"
    assert os.environ["HF_ENDPOINT"] == "https://huggingface.co"


def test_hf_mirror_artifact_source_uses_default_endpoint(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    model_endpoint = {}
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    def fake_model_from_pretrained(*args, **kwargs):
        model_endpoint["value"] = os.environ.get("HF_ENDPOINT")
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return fake_tokenizer

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source="hf_mirror",
        )
    )
    llm.load_model()

    assert model_endpoint["value"] == "https://hf-mirror.com"
    assert "HF_ENDPOINT" not in os.environ


def test_hf_mirror_failure_does_not_fallback_to_huggingface(monkeypatch):
    calls = []
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    def fake_model_from_pretrained(*args, **kwargs):
        calls.append((args, os.environ.get("HF_ENDPOINT")))
        raise RuntimeError("mirror unavailable")

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source="hf_mirror",
        )
    )

    with pytest.raises(ValueError, match="mirror unavailable"):
        llm.load_model()

    assert calls == [(("demo-model",), "https://hf-mirror.com")]
    assert "HF_ENDPOINT" not in os.environ


def test_modelscope_artifact_source_downloads_snapshot_then_loads_local_path(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    snapshot = {}
    model_load = {}
    tokenizer_load = {}

    def fake_snapshot_download(*args, **kwargs):
        snapshot["args"] = args
        snapshot["kwargs"] = kwargs
        return "D:/modelscope/snapshot/demo-model"

    def fake_model_from_pretrained(*args, **kwargs):
        model_load["args"] = args
        model_load["kwargs"] = kwargs
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        tokenizer_load["args"] = args
        tokenizer_load["kwargs"] = kwargs
        return fake_tokenizer

    monkeypatch.setattr("llm_stp.llms.hf_llm.snapshot_download", fake_snapshot_download, raising=False)
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="remote-model",
            artifact_source="modelscope",
            modelscope_model_id="scope/demo-model",
            model_cache_dir="ms-cache",
            revision="v1",
        )
    )
    llm.load_model()

    assert snapshot["args"] == ("scope/demo-model",)
    assert snapshot["kwargs"]["cache_dir"] == "ms-cache"
    assert snapshot["kwargs"]["revision"] == "v1"
    assert model_load["args"] == ("D:/modelscope/snapshot/demo-model",)
    assert tokenizer_load["args"] == ("D:/modelscope/snapshot/demo-model",)
    assert model_load["kwargs"]["local_files_only"] is True
    assert tokenizer_load["kwargs"]["local_files_only"] is True


def test_modelscope_artifact_source_fails_clearly_when_dependency_missing(monkeypatch):
    monkeypatch.delattr("llm_stp.llms.hf_llm.snapshot_download", raising=False)

    def fake_import_module(name):
        if name == "modelscope":
            raise ImportError("missing modelscope")
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr("llm_stp.llms.hf_llm.importlib.import_module", fake_import_module)

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="remote-model",
            artifact_source="modelscope",
        )
    )

    with pytest.raises(ValueError, match="pip install modelscope"):
        llm.load_model()


def test_modelscope_snapshot_failure_does_not_fallback_to_huggingface(monkeypatch):
    calls = []

    def fake_snapshot_download(*args, **kwargs):
        calls.append(("snapshot", args, kwargs))
        raise RuntimeError("modelscope unavailable")

    def fake_model_from_pretrained(*args, **kwargs):
        calls.append(("transformers", args, kwargs))
        return FakeModel()

    monkeypatch.setattr("llm_stp.llms.hf_llm.snapshot_download", fake_snapshot_download, raising=False)
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="remote-model",
            artifact_source="modelscope",
            modelscope_model_id="scope/demo-model",
        )
    )

    with pytest.raises(ValueError, match="modelscope unavailable"):
        llm.load_model()

    assert calls == [
        (
            "snapshot",
            ("scope/demo-model",),
            {"cache_dir": "./models", "revision": None},
        )
    ]


def test_huggingface_load_model_passes_optional_acceleration_kwargs(monkeypatch):
    fake_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    model_load = {}
    compiled = {}

    def fake_model_from_pretrained(*args, **kwargs):
        model_load["args"] = args
        model_load["kwargs"] = kwargs
        return fake_model

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return fake_tokenizer

    def fake_compile(model):
        compiled["model"] = model
        return model

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )
    monkeypatch.setattr("llm_stp.llms.hf_llm.torch.compile", fake_compile)

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            attn_implementation="flash_attention_2",
            low_cpu_mem_usage=True,
            load_in_4bit=True,
            compile_model=True,
        )
    )
    llm.load_model()

    assert model_load["args"] == ("demo-model",)
    assert model_load["kwargs"]["attn_implementation"] == "flash_attention_2"
    assert model_load["kwargs"]["low_cpu_mem_usage"] is True
    assert model_load["kwargs"]["load_in_4bit"] is True
    assert "load_in_8bit" not in model_load["kwargs"]
    assert compiled["model"] is fake_model


def test_huggingface_peft_load_uses_compatible_load_kwargs_without_compile(monkeypatch):
    base_model = FakeModel()
    merged_model = FakeModel()
    fake_tokenizer = FakeTokenizer()
    model_load = {}
    peft_load = {}
    compile_called = {"called": False}

    class FakePeftConfig:
        base_model_name_or_path = "base-model"

    class FakePeftModel:
        def __init__(self, base):
            self.base = base

        def merge_and_unload(self):
            return merged_model

    def fake_peft_config_from_pretrained(path):
        assert path == "peft-dir"
        return FakePeftConfig()

    def fake_model_from_pretrained(*args, **kwargs):
        model_load["args"] = args
        model_load["kwargs"] = kwargs
        return base_model

    def fake_peft_from_pretrained(model, path):
        peft_load["model"] = model
        peft_load["path"] = path
        return FakePeftModel(model)

    def fake_tokenizer_from_pretrained(*args, **kwargs):
        return fake_tokenizer

    def fake_compile(model):
        compile_called["called"] = True
        return model

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.PeftConfig.from_pretrained",
        fake_peft_config_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.PeftModel.from_pretrained",
        fake_peft_from_pretrained,
    )
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoTokenizer.from_pretrained",
        fake_tokenizer_from_pretrained,
    )
    monkeypatch.setattr("llm_stp.llms.hf_llm.torch.compile", fake_compile)

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            peft_model_dir="peft-dir",
            attn_implementation="sdpa",
            low_cpu_mem_usage=False,
            load_in_8bit=True,
            compile_model=False,
        )
    )
    llm.load_model()

    assert model_load["args"] == ("base-model",)
    assert model_load["kwargs"]["return_dict"] is True
    assert model_load["kwargs"]["attn_implementation"] == "sdpa"
    assert model_load["kwargs"]["low_cpu_mem_usage"] is False
    assert model_load["kwargs"]["load_in_8bit"] is True
    assert "load_in_4bit" not in model_load["kwargs"]
    assert peft_load == {"model": base_model, "path": "peft-dir"}
    assert llm.model is merged_model
    assert compile_called["called"] is False


def test_huggingface_load_model_classifies_oom_as_fatal_backend_error(monkeypatch):
    def fake_model_from_pretrained(*args, **kwargs):
        raise RuntimeError("CUDA out of memory while loading weights")

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source="local",
            local_model_dir="D:/models/demo-model",
        )
    )

    with pytest.raises(LLMBackendFatalError, match="demo-model"):
        llm.load_model()

    with pytest.raises(LLMBackendFatalError, match="local"):
        llm.load_model()


def test_huggingface_generate_releases_gpu_resources_before_raising_fatal_oom(monkeypatch):
    released = {}
    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.release_gpu_resources",
        lambda model, tokenizer: released.update({"model": model, "tokenizer": tokenizer}),
    )

    llm = HuggingFaceLLM(HuggingFaceLLMConfig(model_name="demo-model"))
    llm.tokenizer = FakeTokenizer()
    llm.model = OOMModel()

    with pytest.raises(LLMBackendFatalError, match="CUDA out of memory"):
        llm.generate(
            [{"role": "user", "content": "hi"}],
            LLMGenerateConfig(max_tokens=7, temperature=0, top_p=0.9),
        )

    assert released["model"] is llm.model
    assert released["tokenizer"] is llm.tokenizer


@pytest.mark.parametrize(
    ("artifact_source", "error_message"),
    [
        ("local", "No such file or directory"),
        ("huggingface", "401 authentication failed"),
        ("hf_mirror", "403 permission denied"),
        ("hf_mirror", "download timeout after 30s"),
        ("huggingface", "unsupported device_map setting"),
        ("huggingface", "unsupported attn_implementation"),
        ("huggingface", "unsupported dtype"),
    ],
)
def test_huggingface_load_model_classifies_configuration_and_source_failures_as_fatal(
    monkeypatch,
    artifact_source,
    error_message,
):
    def fake_model_from_pretrained(*args, **kwargs):
        raise RuntimeError(error_message)

    monkeypatch.setattr(
        "llm_stp.llms.hf_llm.AutoModelForCausalLM.from_pretrained",
        fake_model_from_pretrained,
    )

    llm = HuggingFaceLLM(
        HuggingFaceLLMConfig(
            model_name="demo-model",
            artifact_source=artifact_source,
            local_model_dir="D:/models/demo-model" if artifact_source == "local" else None,
        )
    )

    with pytest.raises(LLMBackendFatalError, match="artifact source"):
        llm.load_model()

    with pytest.raises(LLMBackendFatalError, match=artifact_source):
        llm.load_model()


def test_huggingface_generate_parameter_error_can_remain_sample_error():
    llm = HuggingFaceLLM(HuggingFaceLLMConfig(model_name="demo-model"))
    llm.tokenizer = FakeTokenizer()
    llm.model = FakeModel()

    def raise_parameter_error(**kwargs):
        raise ValueError("bad generation parameter")

    llm.model.generate = raise_parameter_error

    with pytest.raises(ValueError, match="bad generation parameter"):
        llm.generate(
            [{"role": "user", "content": "hi"}],
            LLMGenerateConfig(max_tokens=7, temperature=0, top_p=0.9),
        )
