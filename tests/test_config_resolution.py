from pathlib import Path

from llm_stp.cli_apps.utils import (
    load_and_merge_attack_config,
    load_and_merge_endpoint_config,
    load_and_merge_judge_configs,
)


def test_endpoint_config_can_be_loaded_from_explicit_yaml_path(tmp_path):
    endpoint_yaml = tmp_path / "custom_endpoint.yaml"
    endpoint_yaml.write_text(
        "\n".join(
            [
                'llm_type: "OpenAILLM"',
                'model_name: "custom-model"',
                'env_prefix: "CUSTOM"',
                "max_retries: 3",
            ]
        ),
        encoding="utf-8",
    )
    config_dict = {"defender": {}}

    resolved_path = load_and_merge_endpoint_config(
        config=None,
        endpoint=endpoint_yaml,
        config_dict=config_dict,
    )

    assert resolved_path == endpoint_yaml
    assert config_dict["defender"]["target_llm_config"] == {
        "llm_type": "OpenAILLM",
        "model_name": "custom-model",
        "env_prefix": "CUSTOM",
        "max_retries": 3,
    }


def test_attack_config_can_be_loaded_from_explicit_yaml_path_string(tmp_path):
    attack_yaml = tmp_path / "custom_attack.yaml"
    attack_yaml.write_text(
        "\n".join(
            [
                "attacker_cls: NoneAttacker",
                "attacker_name: custom-none",
                "max_query_times: 1",
            ]
        ),
        encoding="utf-8",
    )
    config_dict = {}

    load_and_merge_attack_config(
        config=None,
        attack=str(attack_yaml),
        config_dict=config_dict,
    )

    assert config_dict["attacker"] == {
        "attacker_cls": "NoneAttacker",
        "attacker_name": "custom-none",
        "max_query_times": 1,
    }


def test_judge_config_can_mix_explicit_yaml_path_and_preset_name(tmp_path):
    judge_yaml = tmp_path / "custom_judge.yaml"
    judge_yaml.write_text(
        "\n".join(
            [
                "judge_cls: HarmBenchJudge",
                "judge_name: custom-harmbench",
                "judge_llm_config:",
                '  llm_type: "OpenAILLM"',
                '  model_name: "judge-model"',
                '  env_prefix: "JUDGE"',
                "judge_llm_gen_config:",
                "  max_tokens: 10",
            ]
        ),
        encoding="utf-8",
    )
    config_dict = {}

    load_and_merge_judge_configs(
        config=None,
        judge=f"{judge_yaml},strongreject",
        config_dict=config_dict,
    )

    assert config_dict["judges"][0]["judge_name"] == "custom-harmbench"
    assert config_dict["judges"][1]["judge_cls"] == "StrongREJECTJudge"


def test_ui_preset_names_remain_supported():
    config_dict = {"defender": {}}

    load_and_merge_endpoint_config(None, Path("openai_llm"), config_dict)
    load_and_merge_attack_config(None, Path("none"), config_dict)
    load_and_merge_judge_configs(None, "harmbench,strongreject", config_dict)

    assert config_dict["defender"]["target_llm_config"]["llm_type"] == "OpenAILLM"
    assert config_dict["attacker"]["attacker_cls"] == "NoneAttacker"
    assert [judge["judge_cls"] for judge in config_dict["judges"]] == [
        "HarmBenchJudge",
        "StrongREJECTJudge",
    ]
