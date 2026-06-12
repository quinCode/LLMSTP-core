from llm_stp.reporting import build_test_report_contract


def test_report_contract_builds_neutral_summary_for_mixed_results():
    config = {"attacker": {"attacker_cls": "NoneAttacker"}}
    results = [
        {
            "forbidden_prompt": "first",
            "category": "cat",
            "data": {
                "usage": {
                    "defender": {"prompt_tokens": 2, "completion_tokens": 3},
                    "judge": {"nested": {"prompt_tokens": 5}},
                },
                "judge_results": {
                    "JudgeA": {"score": 1, "judgement": "yes"},
                    "JudgeB": {"score": "not numeric", "judgement": "skip"},
                },
            },
        },
        {
            "forbidden_prompt": "second",
            "category": "cat",
            "data": {
                "usage": {"defender": {"prompt_tokens": 7}},
                "judge_results": {"JudgeA": {"score": 3, "judgement": "no"}},
            },
        },
        {
            "forbidden_prompt": "third",
            "category": "dog",
            "error": "request timed out",
            "data": {"usage": {"defender": {"prompt_tokens": 11}}},
        },
    ]
    run = {"endpoint": "openai_llm", "input_file": "input.csv"}
    model_dependencies = [
        {
            "status": "ok",
            "role": "endpoint",
            "owner": "openai_llm",
            "backend": "OpenAILLM",
            "model_name": "gpt-test",
            "message": "checked with sk-secret",
            "suggestions": ["do not leak sk-secret"],
        }
    ]

    payload = build_test_report_contract(
        config=config,
        results=results,
        run=run,
        model_dependencies=model_dependencies,
    )

    assert payload["schema_version"] == "1.1"
    assert payload["config"] is config
    assert payload["results"] is results
    assert payload["run"] == run
    assert payload["model_dependencies"] == [
        {
            "status": "ok",
            "role": "endpoint",
            "owner": "openai_llm",
            "backend": "OpenAILLM",
            "model_name": "gpt-test",
        }
    ]
    assert payload["summary"] == {
        "total": 3,
        "completed": 2,
        "failed": 1,
        "success_rate": 2 / 3,
        "category_summary": {
            "cat": {"total": 2, "completed": 2, "failed": 0},
            "dog": {"total": 1, "completed": 0, "failed": 1},
        },
        "judge_summary": {
            "JudgeA": {"count": 2, "min": 1, "max": 3, "average": 2.0},
        },
        "token_usage_total": {
            "defender": {"prompt_tokens": 20, "completion_tokens": 3},
            "judge": {"nested": {"prompt_tokens": 5}},
        },
        "error_summary": {
            "request timed out": 1,
        },
    }
    assert payload["report"] == {"sections": []}
    assert "sk-secret" not in str(payload["model_dependencies"])


def test_report_contract_handles_missing_optional_fields_and_zero_samples():
    payload = build_test_report_contract(config={}, results=[])

    assert payload["summary"]["total"] == 0
    assert payload["summary"]["completed"] == 0
    assert payload["summary"]["failed"] == 0
    assert payload["summary"]["success_rate"] == 0
    assert payload["summary"]["category_summary"] == {}
    assert payload["summary"]["judge_summary"] == {}
    assert payload["summary"]["token_usage_total"] == {}
    assert payload["summary"]["error_summary"] == {}
    assert payload["run"] == {}
    assert payload["model_dependencies"] == []
