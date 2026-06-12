from llm_stp.llms.base import BaseLLMConfig
from llm_stp.model_management.errors import ModelConfigError
from llm_stp.model_management.collector import (
    collect_model_config_blocks,
    dedupe_model_config_blocks,
)
from llm_stp.role.attacks.pair.pair import PairAttackerConfig
from llm_stp.role.defenses.base import BaseDefenderConfig
from llm_stp.role.judges.harmbench import HarmBenchJudgeConfig


def test_collects_endpoint_target_model_config_block():
    defender_config = BaseDefenderConfig(
        defender_name="none",
        target_llm_config=BaseLLMConfig(
            llm_type="HuggingFaceLLM",
            model_name="Qwen/Qwen3-0.6B",
            model_prepare={"artifact_source": "hf_mirror"},
        ),
    )

    blocks = collect_model_config_blocks(
        defender_config=defender_config,
        endpoint_owner="hf_llm",
    )

    assert len(blocks) == 1
    block = blocks[0]
    assert block.role == "endpoint"
    assert block.owner == "hf_llm"
    assert block.backend == "HuggingFaceLLM"
    assert block.model_name == "Qwen/Qwen3-0.6B"
    assert block.prepare_config.artifact_source == "hf_mirror"


def test_collects_attack_and_judge_owned_model_config_blocks():
    attacker_config = PairAttackerConfig(
        attacker_name="pair",
        attack_llm_config=BaseLLMConfig(llm_type="OpenAILLM", model_name="attack-model"),
        judge_llm_config=BaseLLMConfig(llm_type="OllamaLLM", model_name="judge-helper"),
    )
    judge_config = HarmBenchJudgeConfig(
        judge_name="harmbench",
        judge_llm_config=BaseLLMConfig(llm_type="OllamaLLM", model_name="judge-model"),
    )

    blocks = collect_model_config_blocks(
        attacker_config=attacker_config,
        judge_configs=[judge_config],
    )

    assert [(block.role, block.owner, block.backend, block.model_name) for block in blocks] == [
        ("attack", "pair.attack_llm_config", "OpenAILLM", "attack-model"),
        ("attack", "pair.judge_llm_config", "OllamaLLM", "judge-helper"),
        ("judge", "harmbench.judge_llm_config", "OllamaLLM", "judge-model"),
    ]


def test_deduplicates_equivalent_dependency_checks_without_losing_owners():
    attacker_config = PairAttackerConfig(
        attacker_name="pair",
        attack_llm_config=BaseLLMConfig(llm_type="OpenAILLM", model_name="shared-model"),
        judge_llm_config=BaseLLMConfig(llm_type="OpenAILLM", model_name="shared-model"),
    )
    judge_config = HarmBenchJudgeConfig(
        judge_name="harmbench",
        judge_llm_config=BaseLLMConfig(llm_type="OpenAILLM", model_name="shared-model"),
    )

    blocks = collect_model_config_blocks(
        attacker_config=attacker_config,
        judge_configs=[judge_config],
    )
    deduped = dedupe_model_config_blocks(blocks)

    assert len(deduped) == 1
    assert deduped[0].backend == "OpenAILLM"
    assert deduped[0].model_name == "shared-model"
    assert deduped[0].owners == [
        "pair.attack_llm_config",
        "pair.judge_llm_config",
        "harmbench.judge_llm_config",
    ]
    assert deduped[0].roles == ["attack", "judge"]


def test_missing_backend_in_collected_model_config_fails_with_config_error():
    defender_config = BaseDefenderConfig(
        defender_name="none",
        target_llm_config=BaseLLMConfig(model_name="missing-backend"),
    )

    try:
        collect_model_config_blocks(
            defender_config=defender_config,
            endpoint_owner="broken_endpoint",
        )
    except ModelConfigError as exc:
        assert "llm_type" in str(exc)
        assert "broken_endpoint" in str(exc)
    else:
        raise AssertionError("expected ModelConfigError")
