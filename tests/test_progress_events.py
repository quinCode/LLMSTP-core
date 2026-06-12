import json
import math

from llm_stp.cli_apps.inference import (
    PROGRESS_EVENT_PREFIX,
    _progress_event_line,
    _prompt_preview,
)


def test_progress_event_line_uses_jsonl_prefix_and_type():
    line = _progress_event_line("sample_completed", index=1, total=3, category="demo")

    assert line.startswith(PROGRESS_EVENT_PREFIX)
    payload = json.loads(line[len(PROGRESS_EVENT_PREFIX):])
    assert payload["type"] == "sample_completed"
    assert payload["index"] == 1
    assert payload["total"] == 3
    assert payload["category"] == "demo"


def test_progress_event_line_sanitizes_nan_values():
    line = _progress_event_line("sample_started", category=math.nan, nested={"value": math.nan})

    payload = json.loads(line[len(PROGRESS_EVENT_PREFIX):])
    assert payload["category"] is None
    assert payload["nested"]["value"] is None


def test_prompt_preview_is_single_line_and_limited():
    preview = _prompt_preview("line 1\nline 2 " + ("x" * 200), limit=20)

    assert "\n" not in preview
    assert len(preview) <= 23
    assert preview.endswith("...")
