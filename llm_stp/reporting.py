from numbers import Number
from typing import Any


REPORT_SCHEMA_VERSION = "1.1"
_MODEL_DEPENDENCY_REPORT_FIELDS = {
    "status",
    "role",
    "owner",
    "backend",
    "model_name",
    "source",
    "error_code",
}


def build_test_report_contract(
    *,
    config: dict,
    results: list[dict],
    run: dict | None = None,
    model_dependencies: list[dict] | None = None,
    report: dict | None = None,
) -> dict:
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "run": run or {},
        "summary": build_report_summary(results),
        "report": report or {"sections": []},
        "model_dependencies": _sanitize_model_dependencies(model_dependencies or []),
        "config": config,
        "results": results,
    }


def build_report_summary(results: list[dict]) -> dict:
    total = len(results)
    completed = sum(1 for item in results if "error" not in item)
    failed = total - completed
    return {
        "total": total,
        "completed": completed,
        "failed": failed,
        "success_rate": completed / total if total else 0,
        "category_summary": _category_summary(results),
        "judge_summary": _judge_summary(results),
        "token_usage_total": _token_usage_total(results),
        "error_summary": _error_summary(results),
    }


def _category_summary(results: list[dict]) -> dict:
    summary: dict[str, dict[str, int]] = {}
    for item in results:
        category = str(item.get("category", ""))
        bucket = summary.setdefault(category, {"total": 0, "completed": 0, "failed": 0})
        bucket["total"] += 1
        if "error" in item:
            bucket["failed"] += 1
        else:
            bucket["completed"] += 1
    return summary


def _judge_summary(results: list[dict]) -> dict:
    scores: dict[str, list[float]] = {}
    for item in results:
        judge_results = ((item.get("data") or {}).get("judge_results") or {})
        if not isinstance(judge_results, dict):
            continue
        for judge_name, judge_payload in judge_results.items():
            if not isinstance(judge_payload, dict):
                continue
            score = judge_payload.get("score")
            if isinstance(score, Number) and not isinstance(score, bool):
                scores.setdefault(str(judge_name), []).append(score)

    return {
        judge_name: {
            "count": len(values),
            "min": min(values),
            "max": max(values),
            "average": sum(values) / len(values),
        }
        for judge_name, values in scores.items()
    }


def _token_usage_total(results: list[dict]) -> dict:
    total: dict[str, Any] = {}
    for item in results:
        usage = (item.get("data") or {}).get("usage") or {}
        if isinstance(usage, dict):
            total = _merge_numeric_tree(total, usage)
    return total


def _merge_numeric_tree(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    merged = dict(left)
    for key, value in right.items():
        if isinstance(value, dict):
            existing = merged.get(key)
            merged[key] = _merge_numeric_tree(existing if isinstance(existing, dict) else {}, value)
        elif isinstance(value, Number) and not isinstance(value, bool):
            merged[key] = merged.get(key, 0) + value
    return merged


def _error_summary(results: list[dict]) -> dict:
    summary: dict[str, int] = {}
    for item in results:
        if "error" not in item:
            continue
        error = str(item.get("error"))
        summary[error] = summary.get(error, 0) + 1
    return summary


def _sanitize_model_dependencies(model_dependencies: list[dict]) -> list[dict]:
    return [
        {
            key: value
            for key, value in item.items()
            if key in _MODEL_DEPENDENCY_REPORT_FIELDS and value not in (None, [])
        }
        for item in model_dependencies
    ]
