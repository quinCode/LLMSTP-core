from llm_stp.cli_apps import utils


def test_display_token_info_handles_nested_judge_usage(monkeypatch):
    printed = []

    monkeypatch.setattr(utils.console, "print", lambda *args, **kwargs: printed.append("".join(map(str, args))))

    utils.display_token_info({
        "attacker": {"prompt_tokens": 0, "completion_tokens": 0},
        "defender": {"prompt_tokens": 12, "completion_tokens": 34},
        "judge": {
            "prompt_tokens": {"HarmBench_model": 56},
            "completion_tokens": {"HarmBench_model": 7},
        },
    })

    output = "\n".join(printed)
    assert "Prompt: 68" in output
    assert "Completion: 41" in output
    assert "Total: 109" in output


def test_display_token_info_handles_empty_and_unknown_usage(monkeypatch):
    printed = []

    monkeypatch.setattr(utils.console, "print", lambda *args, **kwargs: printed.append("".join(map(str, args))))

    utils.display_token_info({
        "attacker": {"prompt_tokens": 1, "completion_tokens": None},
        "judge": {"prompt_tokens": {}, "completion_tokens": {"judge-a": 2}},
    })

    output = "\n".join(printed)
    assert "Prompt: 1" in output
    assert "Completion: 2" in output
    assert "Total: 3" in output
