from llm_stp.utils import parse_configs_from_dict
from llm_stp.utils import ComponentRegistry


def test_first_party_configs_parse_without_entry_point_metadata(monkeypatch):
    from llm_stp.llms import llm_config_registry
    from llm_stp.role.attacks import attacker_config_registry
    from llm_stp.role.defenses import defender_config_registry

    for registry in (attacker_config_registry, defender_config_registry, llm_config_registry):
        monkeypatch.setattr(registry, "_components", {})
        monkeypatch.setattr(registry, "_loaded", True)

    attacker, defender, judges = parse_configs_from_dict({
        "attacker": {
            "attacker_cls": "NoneAttacker",
            "attacker_name": "none",
            "max_query_times": 1,
        },
        "defender": {
            "defender_cls": "NoneDefender",
            "defender_name": "none",
            "target_llm_config": {
                "llm_type": "OpenAILLM",
                "model_name": "demo-model",
                "env_prefix": "DEMO",
            },
            "target_llm_gen_config": {"max_tokens": 16},
        },
        "judges": [],
    })

    assert attacker.attacker_cls == "NoneAttacker"
    assert defender.defender_cls == "NoneDefender"
    assert defender.target_llm_config.llm_type == "OpenAILLM"
    assert judges == []


def test_entry_point_component_takes_precedence_over_builtin_fallback():
    class BuiltinComponent:
        pass

    class EntryPointComponent:
        pass

    registry = ComponentRegistry(
        "component",
        object,
        "example.components",
        {"DemoComponent": BuiltinComponent},
    )
    registry._loaded = True
    registry._components = {"DemoComponent": EntryPointComponent}

    assert registry.get_component_class("DemoComponent") is EntryPointComponent
