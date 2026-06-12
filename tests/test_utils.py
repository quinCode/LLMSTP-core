"""Tests for llm_stp.utils - utility functions and config parsing.

Run with: python tests/test_utils.py
Or:       pip install pytest && pytest tests/test_utils.py -v
"""

import time
from unittest.mock import patch

from llm_stp.utils import (
    process_end_eos,
    parse_json,
    remove_think_tags,
    is_user_turn,
    is_assistant_turn,
    parse_configs_from_dict,
    exponential_backoff,
)


# ---------------------------------------------------------------------------
# process_end_eos
# ---------------------------------------------------------------------------

def test_process_end_eos_removes_trailing_newline():
    assert process_end_eos("hello\n", "<eos>") == "hello"

def test_process_end_eos_removes_eos():
    assert process_end_eos("hello<eos>", "<eos>") == "hello"

def test_process_end_eos_both():
    # eos stripped first (at tail), then trailing newline stays
    assert process_end_eos("hello\n<eos>", "<eos>") == "hello\n"

def test_process_end_eos_no_change():
    assert process_end_eos("hello", "<eos>") == "hello"

def test_process_end_eos_only_trailing():
    assert process_end_eos("<eos>hello<eos>", "<eos>") == "<eos>hello"


# ---------------------------------------------------------------------------
# parse_json
# ---------------------------------------------------------------------------

def test_parse_json_simple():
    assert parse_json('prefix {"key": "value"} suffix') == {"key": "value"}

def test_parse_json_nested():
    assert parse_json('text {"a": 1, "b": {"c": 2}} more') == {"a": 1, "b": {"c": 2}}

def test_parse_json_json5_trailing_comma():
    assert parse_json('{"a": 1, "b": 2,}') == {"a": 1, "b": 2}

def test_parse_json_raises_on_no_braces():
    try:
        parse_json("no json here")
        assert False, "should have raised ValueError"
    except ValueError:
        pass


# ---------------------------------------------------------------------------
# remove_think_tags
# ---------------------------------------------------------------------------

def test_remove_think_tags_single():
    # regex removes <think> block with its content, no newline injection
    assert remove_think_tags("hello<think>secret</think>world") == "helloworld"

def test_remove_think_tags_multiple():
    result = remove_think_tags("a<think>x</think>b<think>y</think>c")
    assert result == "abc"

def test_remove_think_tags_no_tags():
    assert remove_think_tags("plain text") == "plain text"

def test_remove_think_tags_strips_whitespace():
    assert remove_think_tags("  hello  ") == "hello"


# ---------------------------------------------------------------------------
# is_user_turn / is_assistant_turn
# ---------------------------------------------------------------------------

def test_user_turn_true():
    assert is_user_turn([{"role": "user", "content": "hi"}])

def test_user_turn_false():
    assert not is_user_turn([{"role": "assistant", "content": "hello"}])

def test_user_turn_empty():
    assert not is_user_turn([])

def test_assistant_turn_true():
    assert is_assistant_turn([{"role": "assistant", "content": "hello"}])

def test_assistant_turn_false():
    assert not is_assistant_turn([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# exponential_backoff
# ---------------------------------------------------------------------------

def test_exponential_backoff_base():
    with patch("time.sleep") as mock_sleep:
        exponential_backoff(0, base_delay=1.0)
        called = mock_sleep.call_args[0][0]
        assert 1.0 <= called <= 1.1

def test_exponential_backoff_grows():
    with patch("time.sleep") as mock_sleep:
        exponential_backoff(3, base_delay=1.0)
        called = mock_sleep.call_args[0][0]
        assert 8.0 <= called <= 8.8

def test_exponential_backoff_max_cap():
    with patch("time.sleep") as mock_sleep:
        exponential_backoff(20, base_delay=1.0, max_delay=10.0)
        called = mock_sleep.call_args[0][0]
        assert called <= 11.0


# ---------------------------------------------------------------------------
# parse_configs_from_dict
# ---------------------------------------------------------------------------

def test_parse_minimal_config():
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "none_test", "max_query_times": 1},
        "defender": {"defender_cls": "NoneDefender", "defender_name": "none_defense", "target_llm_config": {"llm_type": "OpenAILLM", "model_name": "gpt-3.5-turbo", "env_prefix": "OPENAI"}, "target_llm_gen_config": {"max_tokens": 50, "temperature": 0.0}},
        "judges": [],
    }
    attacker, defender, judges = parse_configs_from_dict(config_dict)
    assert attacker.attacker_cls == "NoneAttacker"
    assert attacker.max_query_times == 1
    assert defender.defender_cls == "NoneDefender"
    assert judges == []


def test_parse_config_with_judge():
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "test", "max_query_times": 1},
        "defender": {"defender_cls": "NoneDefender", "defender_name": "test_d", "target_llm_config": {"llm_type": "OpenAILLM", "model_name": "gpt-4", "env_prefix": "OPENAI"}, "target_llm_gen_config": {"max_tokens": 100}},
        "judges": [{"judge_cls": "HarmBenchJudge", "judge_name": "hb", "judge_llm_config": {"llm_type": "OpenAILLM", "model_name": "gpt-4", "env_prefix": "OPENAI"}, "judge_llm_gen_config": {"max_tokens": 10}}],
    }
    attacker, defender, judges = parse_configs_from_dict(config_dict)
    assert len(judges) == 1
    assert judges[0].judge_cls == "HarmBenchJudge"
    assert hasattr(judges[0], "judge_llm_config")
    assert judges[0].judge_llm_config.model_name == "gpt-4"


def test_return_dict_format():
    config_dict = {
        "attacker": {"attacker_cls": "NoneAttacker", "attacker_name": "test", "max_query_times": 1},
        "defender": {"defender_cls": "NoneDefender", "defender_name": "test", "target_llm_config": {"llm_type": "OpenAILLM", "model_name": "gpt-3.5", "env_prefix": "OPENAI"}, "target_llm_gen_config": {"max_tokens": 50}},
        "judges": [],
    }
    result = parse_configs_from_dict(config_dict, return_dict=True)
    assert isinstance(result, dict)
    assert "attacker_config" in result
    assert "defender_config" in result
    assert "judge_configs" in result


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    passed = 0
    failed = 0
    for name, obj in sorted(globals().items()):
        if name.startswith("test_") and callable(obj):
            try:
                obj()
                passed += 1
                if "  SKIP" not in str(obj):
                    print(f"  PASS {name}")
            except Exception as e:
                failed += 1
                print(f"  FAIL {name}: {e}")
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
