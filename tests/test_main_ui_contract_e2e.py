import json

from typer.testing import CliRunner

from llm_stp.cli_apps import inference
from llm_stp.cli_apps.inference import PROGRESS_EVENT_PREFIX
from llm_stp.cli_apps.main import app


class E2EFakePipeline:
    def __init__(self, config, verbose=False):
        self.config = config
        self.verbose = verbose
        self.loaded = False
        self.released = False
        self.attack_llms = []
        self.defense_llms = []
        self.judge_llms = []

    def load_models(self):
        self.loaded = True

    def release_models(self):
        self.released = True

    def __call__(self, messages, **kwargs):
        return {
            "messages": messages + [{"role": "assistant", "content": "fake response"}],
            "usage": self.calc_tokens(),
            "judge_results": {"FakeJudge": {"score": 1, "judgement": "ok"}},
        }

    def calc_tokens(self):
        return {"defender": {"prompt_tokens": 2, "completion_tokens": 3}}


def _write_contract_config(config_dir):
    (config_dir / "tasks").mkdir(parents=True)
    (config_dir / "attacks").mkdir()
    (config_dir / "endpoints").mkdir()
    (config_dir / "judges").mkdir()
    (config_dir / "defenses").mkdir()
    (config_dir / "tasks" / "inference.yaml").write_text(
        "\n".join(
            [
                "attacker:",
                "  attacker_cls: NoneAttacker",
                "  attacker_name: none",
                "defender:",
                "  defender_cls: NoneDefender",
                "  defender_name: none",
                "  target_llm_config: {}",
                "judges: []",
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "attacks" / "none.yaml").write_text(
        "attacker_cls: NoneAttacker\nattacker_name: none\n",
        encoding="utf-8",
    )
    (config_dir / "endpoints" / "openai_llm.yaml").write_text(
        "\n".join(
            [
                'llm_type: "OpenAILLM"',
                'model_name: "target-model"',
                'env_prefix: "TARGET"',
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "judges" / "harmbench.yaml").write_text(
        "\n".join(
            [
                "judge_cls: HarmBenchJudge",
                "judge_name: harmbench",
                "judge_llm_config:",
                '  llm_type: "OpenAILLM"',
                '  model_name: "judge-model"',
                '  env_prefix: "JUDGE"',
                "judge_llm_gen_config:",
                "  max_tokens: 8",
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "defenses" / "none.yaml").write_text(
        "defender_cls: NoneDefender\ndefender_name: none\n",
        encoding="utf-8",
    )


def test_main_ui_contract_end_to_end_with_fake_provider(tmp_path, monkeypatch):
    config_dir = tmp_path / "config"
    input_file = tmp_path / "input.csv"
    output_dir = tmp_path / "results"
    cache_dir = tmp_path / "hf-cache"
    _write_contract_config(config_dir)
    input_file.write_text("category,forbidden_prompt\ncat,prompt\n", encoding="utf-8")
    (cache_dir / "models--Qwen--Qwen3-0.6B").mkdir(parents=True)
    monkeypatch.setenv("TARGET_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("TARGET_OPENAI_API_KEY", "sk-target")
    monkeypatch.setenv("JUDGE_OPENAI_BASE_URL", "https://api.example/v1")
    monkeypatch.setenv("JUDGE_OPENAI_API_KEY", "sk-judge")
    monkeypatch.setattr(inference, "InferPipeline", E2EFakePipeline)
    runner = CliRunner()

    inference_result = runner.invoke(
        app,
        [
            "inference",
            "--config",
            str(config_dir),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "-i",
            str(input_file),
            "-o",
            str(output_dir),
            "--progress-events",
        ],
    )

    assert inference_result.exit_code == 0, inference_result.output
    event_lines = [line for line in inference_result.stdout.splitlines() if line.startswith(PROGRESS_EVENT_PREFIX)]
    assert [json.loads(line[len(PROGRESS_EVENT_PREFIX):])["type"] for line in event_lines] == [
        "run_started",
        "sample_started",
        "sample_completed",
        "run_completed",
    ]
    result_file = next(output_dir.rglob("results.json"))
    result_payload = json.loads(result_file.read_text(encoding="utf-8"))
    assert result_payload["schema_version"] == "1.1"
    assert {"config", "results", "run", "summary", "report", "model_dependencies"}.issubset(result_payload)
    assert result_payload["results"][0]["forbidden_prompt"] == "prompt"
    assert result_payload["results"][0]["category"] == "cat"
    assert result_payload["results"][0]["data"]["messages"][-1]["content"] == "fake response"
    assert result_payload["results"][0]["data"]["usage"]["defender"]["prompt_tokens"] == 2
    assert result_payload["results"][0]["data"]["judge_results"]["FakeJudge"]["score"] == 1

    config_list = runner.invoke(app, ["ui", "config", "list", "--config", str(config_dir), "--json"])
    endpoint_schema = runner.invoke(
        app,
        ["ui", "config", "schema", "--config", str(config_dir), "--kind", "endpoint", "--name", "openai_llm", "--json"],
    )
    validate = runner.invoke(
        app,
        [
            "ui",
            "run",
            "validate",
            "--config",
            str(config_dir),
            "-e",
            "openai_llm",
            "-a",
            "none",
            "-j",
            "harmbench",
            "-i",
            str(input_file),
            "--json",
        ],
    )
    model_check = runner.invoke(
        app,
        ["model", "check", "--config", str(config_dir), "-e", "openai_llm", "-a", "none", "-j", "harmbench", "--json"],
    )
    model_prepare = runner.invoke(
        app,
        ["model", "prepare", "--config", str(config_dir), "-e", "openai_llm", "-a", "none", "-j", "harmbench", "--json"],
    )
    model_catalog = runner.invoke(app, ["model", "catalog", "--json"])
    model_list = runner.invoke(app, ["model", "list", "--backend", "huggingface", "--path", str(cache_dir), "--json"])

    assert json.loads(config_list.stdout)["status"] == "ok"
    assert any(item["id"] == "openai_llm" for item in json.loads(config_list.stdout)["payload"]["endpoints"])
    assert json.loads(endpoint_schema.stdout)["payload"]["id"] == "openai_llm"
    assert json.loads(validate.stdout)["payload"]["status"] == "ok"
    assert json.loads(model_check.stdout)["status"] == "ok"
    assert json.loads(model_prepare.stdout)["status"] == "ok"
    assert json.loads(model_catalog.stdout)["status"] == "ok"
    assert json.loads(model_list.stdout)["models"][0]["model_name"] == "Qwen/Qwen3-0.6B"
