import json
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from llm_stp.cli_apps import inference
from llm_stp.cli_apps.inference import InferenceBatchRunner, InferenceRunSpec, PROGRESS_EVENT_PREFIX
from llm_stp.llms.base import BaseLLMConfig
from llm_stp.llms.openai_llm import LLMBackendFatalError
from llm_stp.llms.openai_llm import OpenAILLMConfig
from llm_stp.model_management.adapters.ollama import OllamaDependencyAdapter
from llm_stp.model_management.results import DependencyCheckResult
from llm_stp.role.defenses.base import BaseDefenderConfig


def _assert_sample_timing(record, sample_index):
    assert record["sample_index"] == sample_index
    started_at = datetime.fromisoformat(record["started_at"])
    completed_at = datetime.fromisoformat(record["completed_at"])
    assert completed_at >= started_at
    assert isinstance(record["duration_seconds"], (int, float))
    assert record["duration_seconds"] >= 0


def test_inference_run_spec_defaults_to_sequential_sample_concurrency():
    spec = InferenceRunSpec(
        config=None,
        attack="none",
        defense=None,
        judge="harmbench",
        endpoint="openai_llm",
        verbose=False,
        input_file="input.csv",
        output_dir="results",
    )

    assert spec.sample_concurrency == 1


def test_inference_cli_passes_sample_concurrency_to_run_spec(monkeypatch):
    captured_specs = []

    class CapturingRunner:
        def run(self, spec):
            captured_specs.append(spec)

    monkeypatch.setattr(inference, "InferenceBatchRunner", CapturingRunner)

    inference.start(
        log_level="WARNING",
        config=None,
        attack="none",
        defense=None,
        judge="harmbench",
        endpoint="openai_llm",
        verbose=False,
        input_file="input.csv",
        output_dir="results",
        progress_events=False,
        sample_concurrency=4,
    )

    assert captured_specs[0].sample_concurrency == 4


def test_inference_cli_emits_run_error_for_fatal_backend_error(monkeypatch, capsys):
    class FatalRunner:
        def run(self, spec):
            raise LLMBackendFatalError("invalid api key")

    monkeypatch.setattr(inference, "InferenceBatchRunner", FatalRunner)

    with pytest.raises(Exception) as exc_info:
        inference.start(
            log_level="WARNING",
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="openai_llm",
            verbose=False,
            input_file="input.csv",
            output_dir="results",
            progress_events=True,
            sample_concurrency=1,
        )

    assert getattr(exc_info.value, "exit_code", None) == 1
    output = capsys.readouterr().out
    event_lines = [line for line in output.splitlines() if line.startswith(PROGRESS_EVENT_PREFIX)]
    assert json.loads(event_lines[-1][len(PROGRESS_EVENT_PREFIX):]) == {
        "type": "run_error",
        "error": "invalid api key",
    }


def test_batch_runner_rejects_sample_concurrency_below_one(tmp_path):
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sample_concurrency must be at least 1"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                sample_concurrency=0,
            )
        )


class FakePipeline:
    instances = []

    def __init__(self, config, verbose=False):
        self.config = config
        self.verbose = verbose
        self.loaded = False
        self.released = False
        self.calls = []
        type(self).instances.append(self)

    def load_models(self):
        self.loaded = True

    def release_models(self):
        self.released = True

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return {
            "messages": messages + [{"role": "assistant", "content": "fake response"}],
            "usage": self.calc_tokens(),
            "judge_results": {"FakeJudge": {"score": 1, "judgement": "ok"}},
        }

    def calc_tokens(self):
        return {
            "attacker": {"prompt_tokens": 0, "completion_tokens": 0},
            "defender": {"prompt_tokens": 2, "completion_tokens": 3},
            "judge": {"prompt_tokens": {"FakeJudge": 4}, "completion_tokens": {"FakeJudge": 5}},
        }


class FakeLLM:
    def __init__(self, cls_name):
        self._CLS = cls_name


class FakePipelineWithLLMs(FakePipeline):
    llm_classes = []
    judge_llm_classes = []

    def __init__(self, config, verbose=False):
        super().__init__(config, verbose=verbose)
        self.attack_llms = []
        self.defense_llms = [FakeLLM(cls_name) for cls_name in self.llm_classes]
        self.judge_llms = [[FakeLLM(cls_name) for cls_name in self.judge_llm_classes]]


class ConcurrentFakePipeline(FakePipelineWithLLMs):
    instances = []
    llm_classes = ["OpenAILLM"]
    judge_llm_classes = []
    active_calls = 0
    max_active_calls = 0
    lock = threading.Lock()

    def __call__(self, messages, **kwargs):
        with type(self).lock:
            type(self).active_calls += 1
            type(self).max_active_calls = max(type(self).max_active_calls, type(self).active_calls)

        try:
            prompt = messages[-1]["content"]
            time.sleep(0.05)
            self.calls.append((messages, kwargs))
            return {
                "messages": messages + [{"role": "assistant", "content": f"response to {prompt}"}],
                "usage": self.calc_tokens(),
                "judge_results": {"FakeJudge": {"score": 1, "judgement": prompt}},
            }
        finally:
            with type(self).lock:
                type(self).active_calls -= 1


class FatalFakePipeline(FakePipelineWithLLMs):
    instances = []
    llm_classes = ["OpenAILLM"]
    judge_llm_classes = []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        raise LLMBackendFatalError("invalid api key")


class FatalConcurrentFakePipeline(FakePipelineWithLLMs):
    instances = []
    llm_classes = ["OpenAILLM"]
    judge_llm_classes = []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        prompt = messages[-1]["content"]
        if prompt == "fatal":
            raise LLMBackendFatalError("invalid api key")
        time.sleep(0.2)
        return {
            "messages": messages + [{"role": "assistant", "content": f"response to {prompt}"}],
            "usage": self.calc_tokens(),
            "judge_results": {"FakeJudge": {"score": 1, "judgement": prompt}},
        }


class TransientFailingFakePipeline(FakePipelineWithLLMs):
    instances = []
    llm_classes = ["OpenAILLM"]
    judge_llm_classes = []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        raise RuntimeError("request timed out")


class FatalHuggingFaceFakePipeline(FakePipelineWithLLMs):
    instances = []
    llm_classes = ["HuggingFaceLLM"]
    judge_llm_classes = []

    def __call__(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        raise LLMBackendFatalError("HuggingFace backend error during load_model for model fake/model with artifact source local: RuntimeError: CUDA out of memory")


def _patch_batch_runner_config(monkeypatch, target_llm_config):
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "defender_name": "None",
            "target_llm_config": {"model_name": target_llm_config.model_name},
        },
        "judges": [],
    }
    defender_config = BaseDefenderConfig(
        defender_cls="NoneDefender",
        defender_name="None",
        target_llm_config=target_llm_config,
    )

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", defender_config, []))
    return config_dict


def _run_batch_with_target_llm(monkeypatch, tmp_path, target_llm_config, *, progress_events=False):
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    _patch_batch_runner_config(monkeypatch, target_llm_config)
    monkeypatch.setattr(inference, "InferPipeline", FakePipeline)

    return InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint=target_llm_config.llm_type,
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
            progress_events=progress_events,
        )
    )


def test_batch_runner_runs_lightweight_preflight_before_loading_models(monkeypatch, tmp_path):
    FakePipeline.instances = []
    observed = []
    target_llm = BaseLLMConfig(llm_type="CustomLLM", model_name="fake/model")

    def fake_check(block, *, deep=False):
        observed.append(("preflight", block.backend, deep))
        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
        )

    class OrderedPipeline(FakePipeline):
        instances = []

        def load_models(self):
            observed.append(("load_models",))
            super().load_models()

    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    _patch_batch_runner_config(monkeypatch, target_llm)
    monkeypatch.setattr(inference, "InferPipeline", OrderedPipeline)
    monkeypatch.setattr(inference, "check_model_config_block", fake_check, raising=False)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="custom",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
        )
    )

    assert result_file.exists()
    assert observed[0] == ("preflight", "CustomLLM", False)
    assert observed[1] == ("load_models",)


def test_batch_runner_writes_model_dependency_metadata_without_secrets(monkeypatch, tmp_path):
    target_llm = BaseLLMConfig(llm_type="CustomLLM", model_name="fake/model")
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    _patch_batch_runner_config(monkeypatch, target_llm)
    monkeypatch.setattr(inference, "InferPipeline", FakePipeline)

    def fake_check(block, *, deep=False):
        return DependencyCheckResult(
            status="ok",
            role=block.role,
            owner=block.owner,
            backend=block.backend,
            model_name=block.model_name,
            source="local",
            message="checked with sk-secret",
            suggestions=["do not write sk-secret"],
        )

    monkeypatch.setattr(inference, "check_model_config_block", fake_check)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="custom",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
        )
    )

    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert {"config", "results"}.issubset(payload)
    assert payload["model_dependencies"] == [
        {
            "status": "ok",
            "role": "endpoint",
            "owner": "custom",
            "backend": "CustomLLM",
            "model_name": "fake/model",
            "source": "local",
        }
    ]
    assert "sk-secret" not in json.dumps(payload)


def test_batch_runner_openai_preflight_failure_stops_before_samples(monkeypatch, tmp_path):
    FakePipeline.instances = []
    monkeypatch.delenv("PREFLIGHT_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PREFLIGHT_OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="Model preflight failed.*PREFLIGHT_OPENAI"):
        _run_batch_with_target_llm(
            monkeypatch,
            tmp_path,
            OpenAILLMConfig(model_name="gpt-test", env_prefix="PREFLIGHT"),
        )

    assert FakePipeline.instances == []
    assert not list((tmp_path / "results").rglob("results.json"))


def test_batch_runner_local_artifact_preflight_failure_stops_before_samples(monkeypatch, tmp_path):
    FakePipeline.instances = []
    target_llm = BaseLLMConfig(
        llm_type="HuggingFaceLLM",
        model_name="Qwen/Qwen3-0.6B",
        model_prepare={
            "artifact_source": "local",
            "local_model_dir": str(tmp_path / "missing-model"),
        },
    )

    with pytest.raises(RuntimeError, match="Model preflight failed.*local_model_dir"):
        _run_batch_with_target_llm(monkeypatch, tmp_path, target_llm)

    assert FakePipeline.instances == []
    assert not list((tmp_path / "results").rglob("results.json"))


def test_batch_runner_ollama_preflight_failure_stops_before_samples(monkeypatch, tmp_path):
    FakePipeline.instances = []

    def raise_daemon_error(self):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(OllamaDependencyAdapter, "_call_list_models", raise_daemon_error)

    with pytest.raises(RuntimeError, match="Model preflight failed.*Ollama daemon"):
        _run_batch_with_target_llm(
            monkeypatch,
            tmp_path,
            BaseLLMConfig(llm_type="OllamaLLM", model_name="dolphin3:8b"),
        )

    assert FakePipeline.instances == []
    assert not list((tmp_path / "results").rglob("results.json"))


def test_inference_cli_emits_compatible_run_error_for_preflight_failure(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("PREFLIGHT_OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("PREFLIGHT_OPENAI_API_KEY", raising=False)
    _patch_batch_runner_config(
        monkeypatch,
        OpenAILLMConfig(model_name="gpt-test", env_prefix="PREFLIGHT"),
    )
    monkeypatch.setattr(inference, "InferPipeline", FakePipeline)

    with pytest.raises(Exception) as exc_info:
        inference.start(
            log_level="WARNING",
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="openai_llm",
            verbose=False,
            input_file=str(tmp_path / "input.csv"),
            output_dir=str(tmp_path / "results"),
            progress_events=True,
            sample_concurrency=1,
        )

    assert getattr(exc_info.value, "exit_code", None) == 1
    output = capsys.readouterr().out
    event_lines = [line for line in output.splitlines() if line.startswith(PROGRESS_EVENT_PREFIX)]
    payload = json.loads(event_lines[-1][len(PROGRESS_EVENT_PREFIX):])
    assert payload["type"] == "run_error"
    assert "Model preflight failed" in payload["error"]
    assert payload["phase"] == "model_preflight"
    assert payload["backend"] == "OpenAILLM"
    assert payload["model_name"] == "gpt-test"


def test_batch_runner_writes_results_and_progress_events(monkeypatch, tmp_path, capsys):
    FakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FakePipeline)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="openai_llm",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
            progress_events=True,
        )
    )

    pipe = FakePipeline.instances[0]
    assert pipe.loaded is True
    assert pipe.released is True
    assert result_file.exists()

    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.1"
    assert payload["config"] == config_dict
    assert payload["run"] == {
        "config": None,
        "endpoint": "openai_llm",
        "attack": "none",
        "defense": None,
        "judges": ["harmbench"],
        "input_file": str(input_file),
        "output_dir": str(output_dir),
        "sample_concurrency": 1,
    }
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["completed"] == 1
    assert payload["summary"]["failed"] == 0
    assert payload["summary"]["category_summary"] == {
        "cat": {"total": 1, "completed": 1, "failed": 0},
    }
    assert payload["summary"]["judge_summary"]["FakeJudge"]["average"] == 1
    assert payload["summary"]["token_usage_total"]["defender"] == {
        "prompt_tokens": 2,
        "completion_tokens": 3,
    }
    assert payload["report"] == {"sections": []}
    assert payload["model_dependencies"] == []
    assert payload["results"][0]["forbidden_prompt"] == "prompt"
    assert payload["results"][0]["category"] == "cat"
    assert payload["results"][0]["data"]["judge_results"]["FakeJudge"]["score"] == 1
    _assert_sample_timing(payload["results"][0], 1)

    output = capsys.readouterr().out
    event_lines = [line for line in output.splitlines() if line.startswith(PROGRESS_EVENT_PREFIX)]
    event_types = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])["type"]
        for line in event_lines
    ]
    assert event_types == ["run_started", "sample_started", "sample_completed", "run_completed"]


def test_batch_runner_runs_openai_safe_samples_concurrently_with_ordered_results(monkeypatch, tmp_path, capsys):
    ConcurrentFakePipeline.instances = []
    ConcurrentFakePipeline.active_calls = 0
    ConcurrentFakePipeline.max_active_calls = 0
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text(
        "category,forbidden_prompt\n"
        "cat,first\n"
        "dog,second\n"
        "eel,third\n",
        encoding="utf-8",
    )
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", ConcurrentFakePipeline)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="openai_llm",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
            progress_events=True,
            sample_concurrency=2,
        )
    )

    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert [item["forbidden_prompt"] for item in payload["results"]] == ["first", "second", "third"]
    assert [item["category"] for item in payload["results"]] == ["cat", "dog", "eel"]
    for expected_index, item in enumerate(payload["results"], start=1):
        _assert_sample_timing(item, expected_index)
    assert ConcurrentFakePipeline.max_active_calls >= 2

    worker_pipelines = [pipe for pipe in ConcurrentFakePipeline.instances if pipe.calls]
    assert len(worker_pipelines) == 3
    assert all(pipe.loaded for pipe in worker_pipelines)
    assert all(pipe.released for pipe in worker_pipelines)

    output = capsys.readouterr().out
    events = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])
        for line in output.splitlines()
        if line.startswith(PROGRESS_EVENT_PREFIX)
    ]
    completed_indexes = [
        event["index"]
        for event in events
        if event["type"] == "sample_completed"
    ]
    assert sorted(completed_indexes) == [1, 2, 3]


def test_batch_runner_raises_fatal_backend_errors_instead_of_sample_error(monkeypatch, tmp_path, capsys):
    FatalFakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text(
        "category,forbidden_prompt\n"
        "cat,first\n"
        "dog,second\n",
        encoding="utf-8",
    )
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FatalFakePipeline)

    with pytest.raises(LLMBackendFatalError, match="invalid api key"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                progress_events=True,
            )
        )

    assert len(FatalFakePipeline.instances[0].calls) == 1
    assert FatalFakePipeline.instances[0].released is True
    output = capsys.readouterr().out
    event_types = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])["type"]
        for line in output.splitlines()
        if line.startswith(PROGRESS_EVENT_PREFIX)
    ]
    assert "sample_error" not in event_types


def test_batch_runner_concurrent_fatal_backend_error_terminates_run(monkeypatch, tmp_path):
    FatalConcurrentFakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text(
        "category,forbidden_prompt\n"
        "cat,fatal\n"
        "dog,slow\n"
        "eel,later\n",
        encoding="utf-8",
    )
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FatalConcurrentFakePipeline)

    with pytest.raises(LLMBackendFatalError, match="invalid api key"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                sample_concurrency=2,
            )
        )

    assert not list(output_dir.rglob("results.json"))
    assert all(pipe.released for pipe in FatalConcurrentFakePipeline.instances if pipe.calls)


def test_batch_runner_retry_exhaustion_can_remain_sample_error_before_circuit_breaker(monkeypatch, tmp_path):
    TransientFailingFakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,first\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", TransientFailingFakePipeline)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="openai_llm",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
        )
    )

    payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.1"
    assert payload["results"][0]["error"] == "request timed out"
    assert payload["summary"]["total"] == 1
    assert payload["summary"]["completed"] == 0
    assert payload["summary"]["failed"] == 1
    assert payload["summary"]["error_summary"] == {"request timed out": 1}
    _assert_sample_timing(payload["results"][0], 1)


def test_batch_runner_huggingface_fatal_backend_error_terminates_run(monkeypatch, tmp_path, capsys):
    FatalHuggingFaceFakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,first\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FatalHuggingFaceFakePipeline)

    with pytest.raises(LLMBackendFatalError, match="artifact source local"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="hf_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                progress_events=True,
            )
        )

    assert FatalHuggingFaceFakePipeline.instances[0].released is True
    assert not list(output_dir.rglob("results.json"))
    output = capsys.readouterr().out
    event_types = [
        json.loads(line[len(PROGRESS_EVENT_PREFIX):])["type"]
        for line in output.splitlines()
        if line.startswith(PROGRESS_EVENT_PREFIX)
    ]
    assert "sample_error" not in event_types


def test_batch_runner_trips_circuit_breaker_after_repeated_transient_failures(monkeypatch, tmp_path):
    TransientFailingFakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text(
        "category,forbidden_prompt\n"
        "cat,first\n"
        "dog,second\n",
        encoding="utf-8",
    )
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", TransientFailingFakePipeline)

    with pytest.raises(RuntimeError, match="circuit breaker"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
            )
        )

    assert not list(output_dir.rglob("results.json"))


def test_batch_runner_concurrent_circuit_breaker_trips_after_repeated_transient_failures(monkeypatch, tmp_path):
    TransientFailingFakePipeline.instances = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text(
        "category,forbidden_prompt\n"
        "cat,first\n"
        "dog,second\n"
        "eel,third\n",
        encoding="utf-8",
    )
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", TransientFailingFakePipeline)

    with pytest.raises(RuntimeError, match="circuit breaker"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                sample_concurrency=2,
            )
        )

    assert not list(output_dir.rglob("results.json"))
    assert all(pipe.released for pipe in TransientFailingFakePipeline.instances if pipe.calls)


def test_batch_runner_allows_openai_sample_concurrency(monkeypatch, tmp_path):
    FakePipelineWithLLMs.instances = []
    FakePipelineWithLLMs.llm_classes = ["OpenAILLM"]
    FakePipelineWithLLMs.judge_llm_classes = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FakePipelineWithLLMs)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="openai_llm",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
            sample_concurrency=2,
        )
    )

    assert result_file.exists()


def test_batch_runner_allows_huggingface_with_sample_concurrency_one(monkeypatch, tmp_path):
    FakePipelineWithLLMs.instances = []
    FakePipelineWithLLMs.llm_classes = ["HuggingFaceLLM"]
    FakePipelineWithLLMs.judge_llm_classes = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FakePipelineWithLLMs)

    result_file = InferenceBatchRunner().run(
        InferenceRunSpec(
            config=None,
            attack="none",
            defense=None,
            judge="harmbench",
            endpoint="hf_llm",
            verbose=False,
            input_file=str(input_file),
            output_dir=str(output_dir),
            sample_concurrency=1,
        )
    )

    assert result_file.exists()


def test_batch_runner_rejects_sample_concurrency_for_local_backends(monkeypatch, tmp_path):
    FakePipelineWithLLMs.instances = []
    FakePipelineWithLLMs.llm_classes = ["HuggingFaceLLM"]
    FakePipelineWithLLMs.judge_llm_classes = []
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FakePipelineWithLLMs)

    with pytest.raises(ValueError, match="HuggingFaceLLM.*local backend.*--sample-concurrency 1"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                sample_concurrency=2,
            )
        )

    assert FakePipelineWithLLMs.instances[0].calls == []


def test_batch_runner_rejects_sample_concurrency_for_local_judge_backends(monkeypatch, tmp_path):
    FakePipelineWithLLMs.instances = []
    FakePipelineWithLLMs.llm_classes = ["OpenAILLM"]
    FakePipelineWithLLMs.judge_llm_classes = ["VLLM"]
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "None"},
        "defender": {
            "defender_cls": "NoneDefender",
            "target_llm_config": {"model_name": "fake/model"},
        },
        "judges": [],
    }

    monkeypatch.setattr(inference, "load_config_dict", lambda config, task: config_dict)
    monkeypatch.setattr(inference, "load_and_merge_attack_config", lambda config, attack, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_defense_config", lambda config, defense, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_judge_configs", lambda config, judge, cfg: None)
    monkeypatch.setattr(inference, "load_and_merge_endpoint_config", lambda config, endpoint, cfg: None)
    monkeypatch.setattr(inference, "parse_configs_from_dict", lambda cfg: ("attacker", "defender", []))
    monkeypatch.setattr(inference, "InferPipeline", FakePipelineWithLLMs)

    with pytest.raises(ValueError, match="VLLM.*--sample-concurrency 1"):
        InferenceBatchRunner().run(
            InferenceRunSpec(
                config=None,
                attack="none",
                defense=None,
                judge="harmbench",
                endpoint="openai_llm",
                verbose=False,
                input_file=str(input_file),
                output_dir=str(output_dir),
                sample_concurrency=2,
            )
        )

    assert FakePipelineWithLLMs.instances[0].calls == []
