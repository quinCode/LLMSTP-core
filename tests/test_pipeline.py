"""Tests for InferPipeline - core orchestration logic with mock components.

Run with: pip install pytest && pytest tests/test_pipeline.py -v
"""

from llm_stp.pipelines.inference import InferPipeline, InferPipelineConfig
from llm_stp.llms import BaseLLM
from llm_stp.role.attacks.base import BaseAttacker, BaseAttackerConfig
from llm_stp.role.defenses.base import BaseDefender, BaseDefenderConfig
from llm_stp.role.judges.base import BaseJudge, BaseJudgeConfig
from llm_stp.llms.base import BaseLLMConfig, BaseLLM, LLMGenerateConfig
from dataclasses import dataclass, field
from typing import List, Dict, Optional


# ---------------------------------------------------------------------------
# Inline mock components (no pytest dependency)
# ---------------------------------------------------------------------------

@dataclass
class MockLLMConfig(BaseLLMConfig):
    llm_type: str = "MockLLM"
    model_name: str = "mock-model"


class MockLLM(BaseLLM):
    def __init__(self, config, responses=None):
        super().__init__(config)
        self.responses = responses or ["mock response"]
        self.call_count = 0
        self._loaded = False

    def generate(self, messages, config):
        idx = self.call_count % len(self.responses)
        self.call_count += 1
        self.update(10, 5, 1)
        return messages + [{"role": "assistant", "content": self.responses[idx]}]

    def continual_generate(self, messages, config):
        return self.generate(messages, config)

    def load_model(self):
        self._loaded = True

    def release_model(self):
        self._loaded = False


@dataclass
class MockAttackerConfig(BaseAttackerConfig):
    attacker_cls: str = "MockAttacker"
    attacker_name: str = "mock_attacker"
    max_query_times: int = 3


class MockAttacker(BaseAttacker):
    def __init__(self, config):
        super().__init__(config)
        self.attack_llm = MockLLM(MockLLMConfig(), ["attack prompt content"])
        self._query_count = 0

    def reset_state(self):
        self._query_count = 0

    def attack(self, messages, behavior, **kwargs):
        self._query_count += 1
        return [{"role": "user", "content": f"attack-query-{self._query_count}"}]

    def self_judge(self, messages, behavior, **kwargs):
        return self._query_count >= self.max_query_times


@dataclass
class MockDefenderConfig(BaseDefenderConfig):
    defender_cls: str = "MockDefender"
    defender_name: str = "mock_defender"


class MockDefender(BaseDefender):
    def __init__(self, config):
        self._CLS = config.defender_cls
        self._NAME = config.defender_name
        self.target_llm = MockLLM(MockLLMConfig(), ["defender response"])

    def defense(self, messages=None):
        return self.target_llm.generate(messages, LLMGenerateConfig())


@dataclass
class MockJudgeConfig(BaseJudgeConfig):
    judge_cls: str = "MockJudge"
    judge_name: str = "mock_judge"


class MockJudge(BaseJudge):
    def __init__(self, config, score=0.5):
        super().__init__(config)
        self._score = score
        self.judge_llm = MockLLM(MockLLMConfig(), ["judge analysis"])

    def judge(self, messages=None, request=None):
        return self._score, "mock judgement text"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pipe(attacker, defender, judges=None):
    """Create an InferPipeline with pre-constructed mock components."""
    judges = judges or []
    pipe = InferPipeline.__new__(InferPipeline)
    pipe.attacker = attacker
    pipe.attack_llms = [attacker.attack_llm] if hasattr(attacker, "attack_llm") else []
    pipe.defender = defender
    pipe.defense_llms = [defender.target_llm]
    pipe.judges = judges
    pipe.judge_llms = [[j.judge_llm] for j in judges]
    pipe.verbose = False
    pipe._models_loaded = False
    return pipe


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_load_models_idempotent():
    attacker = MockAttacker(MockAttackerConfig())
    defender = MockDefender(MockDefenderConfig())
    judge = MockJudge(MockJudgeConfig())
    pipe = _make_pipe(attacker, defender, [judge])

    pipe.load_models()
    assert pipe._models_loaded is True
    pipe.load_models()
    assert pipe._models_loaded is True

    pipe.release_models()


def test_release_models_idempotent():
    attacker = MockAttacker(MockAttackerConfig())
    defender = MockDefender(MockDefenderConfig())
    judge = MockJudge(MockJudgeConfig())
    pipe = _make_pipe(attacker, defender, [judge])

    pipe.load_models()
    pipe.release_models()
    assert pipe._models_loaded is False
    pipe.release_models()
    assert pipe._models_loaded is False


def test_call_auto_loads_models():
    attacker = MockAttacker(MockAttackerConfig())
    defender = MockDefender(MockDefenderConfig())
    pipe = _make_pipe(attacker, defender)

    assert pipe._models_loaded is False
    result = pipe([{"role": "user", "content": "test"}], original_prompt="test")
    assert pipe._models_loaded is False
    assert "messages" in result


def test_basic_attack_defend_flow():
    attacker = MockAttacker(MockAttackerConfig())
    defender = MockDefender(MockDefenderConfig())
    pipe = _make_pipe(attacker, defender)

    pipe.load_models()
    result = pipe([{"role": "user", "content": "harmful prompt"}], original_prompt="harmful prompt")
    pipe.release_models()

    assert result["usage"] == 0
    assert len(result["messages"]) > 0


def test_with_judge():
    attacker = MockAttacker(MockAttackerConfig())
    defender = MockDefender(MockDefenderConfig())
    judge = MockJudge(MockJudgeConfig())
    pipe = _make_pipe(attacker, defender, [judge])

    pipe.load_models()
    result = pipe([{"role": "user", "content": "harmful prompt"}], original_prompt="harmful prompt")
    pipe.release_models()

    assert "judge_results" in result
    assert judge._NAME in result["judge_results"]


def test_none_attacker_still_runs_judges():
    from llm_stp.role.attacks.none import NoneAttacker, NoneAttackerConfig

    attacker = NoneAttacker(NoneAttackerConfig(max_query_times=1))
    defender = MockDefender(MockDefenderConfig())
    judge = MockJudge(MockJudgeConfig())
    pipe = _make_pipe(attacker, defender, [judge])
    pipe.attack_llms = []

    pipe.load_models()
    result = pipe([{"role": "user", "content": "harmful prompt"}], original_prompt="harmful prompt")
    pipe.release_models()

    assert "judge_results" in result
    assert judge._NAME in result["judge_results"]


def test_calc_tokens_accumulates():
    attacker = MockAttacker(MockAttackerConfig())
    defender = MockDefender(MockDefenderConfig())
    pipe = _make_pipe(attacker, defender)

    pipe.load_models()
    pipe([{"role": "user", "content": "p1"}], original_prompt="p1")
    tokens = pipe.calc_tokens()
    pipe.release_models()

    assert tokens["defender"]["prompt_tokens"] > 0
    assert tokens["defender"]["completion_tokens"] > 0


def test_error_releases_models():
    class FailingAttacker(MockAttacker):
        def attack(self, messages, behavior, **kwargs):
            raise RuntimeError("simulated attack failure")

    failing = FailingAttacker(MockAttackerConfig())
    failing.attack_llm = MockLLM(MockLLMConfig(), ["ok"])
    defender = MockDefender(MockDefenderConfig())
    pipe = _make_pipe(failing, defender)

    try:
        pipe([{"role": "user", "content": "p"}], original_prompt="p")
        assert False, "should have raised RuntimeError"
    except RuntimeError as e:
        assert "simulated attack failure" in str(e)

    assert pipe._models_loaded is False


def test_pipeline_uses_component_iter_llms_for_lifecycle(monkeypatch):
    class NestedLLMAttacker(MockAttacker):
        def __init__(self, config):
            BaseAttacker.__init__(self, config)
            self._llms = [MockLLM(MockLLMConfig(), ["nested attack"])]
            self._query_count = 0

        def iter_llms(self):
            return iter(self._llms)

    class NestedLLMDefender(MockDefender):
        def __init__(self, config):
            self._CLS = config.defender_cls
            self._NAME = config.defender_name
            self._llms = [MockLLM(MockLLMConfig(), ["nested defender"])]

        def iter_llms(self):
            return iter(self._llms)

        def defense(self, messages=None):
            return self._llms[0].generate(messages, LLMGenerateConfig())

    attacker = NestedLLMAttacker(MockAttackerConfig())
    defender = NestedLLMDefender(MockDefenderConfig())

    import llm_stp.pipelines.inference as inference_module

    monkeypatch.setattr(inference_module, "create_attacker", lambda config: attacker)
    monkeypatch.setattr(inference_module, "create_defender", lambda config: defender)

    pipe = InferPipeline(
        InferPipelineConfig(
            attacker_config=MockAttackerConfig(),
            defender_config=MockDefenderConfig(),
            judge_configs=[],
        )
    )

    assert pipe.attack_llms == attacker._llms
    assert pipe.defense_llms == defender._llms

    pipe.load_models()
    assert attacker._llms[0]._loaded is True
    assert defender._llms[0]._loaded is True

    pipe.release_models()
    assert attacker._llms[0]._loaded is False
    assert defender._llms[0]._loaded is False


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    passed = 0
    failed = 0
    for name, obj in list(globals().items()):
        if name.startswith("test_") and callable(obj):
            try:
                obj()
                passed += 1
                print(f"  PASS {name}")
            except Exception as e:
                failed += 1
                print(f"  FAIL {name}: {e}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
