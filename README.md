# LLMSTP-main

LLMSTP-main is the core engine for LLM safety testing. It provides the Python
package, CLI, attack/defense/judge components, model backends, configuration
presets, progress events, and result output consumed by `LLMSTP-UI`.

## What This Repository Owns

- CLI entry points for inference and model-management workflows.
- Built-in attack methods, defense modules, judge modules, and LLM backends.
- YAML presets under `llm_stp/config/`.
- JSON templates used by attacks and judges.
- Batch inference, progress events, token usage, reports, and result files.
- Compatibility tests for the UI-main contract.

## Installation

Create and activate a Python environment, then install the package in editable
mode:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

For a minimal development environment, install only the dependencies needed by
the test or workflow you are working on. Some optional model backends require
large native dependencies.

## Quick Start

Run an inference job with preset configs:

```powershell
python -m llm_stp.cli_apps.main inference `
  -e openai_llm `
  -a none `
  -j harmbench `
  -i .\inputs\harmbench.csv `
  -o .\results `
  --progress-events
```

The equivalent installed script is:

```powershell
main inference -e openai_llm -a none -j harmbench -i .\inputs\harmbench.csv -o .\results --progress-events
```

OpenAI-compatible endpoints read credentials from environment variables:

```powershell
$env:DEEPSEEK_OPENAI_BASE_URL="https://api.deepseek.com"
$env:DEEPSEEK_OPENAI_API_KEY="sk-..."
```

The `env_prefix` value in an endpoint YAML determines the environment variable
prefix.

## Configuration Layout

Default presets live under `llm_stp/config/`:

- `tasks/`: top-level task defaults.
- `endpoints/`: target model backend presets.
- `attacks/`: attack method presets.
- `judges/`: judge module presets.

Each CLI config reference resolves as either an explicit YAML path or a preset
name under the active config root.

## Results And Progress

Inference writes `results.json` under:

```text
results/<timestamp>/<model>/<input>/<attacker>/<defender>/results.json
```

The result file keeps this top-level shape for UI compatibility:

```json
{
  "config": {},
  "results": []
}
```

When `--progress-events` is enabled, stdout includes structured event lines:

```text
LLMSTP_EVENT {"type":"sample_started", ...}
```

The `LLMSTP_EVENT ` prefix and existing event fields are part of the UI-main
compatibility contract.

## Testing

Run the test suite:

```powershell
python -m pytest tests
```

Before publishing a pair of UI/main versions, run the workspace integration
gate from the parent workspace:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\integration\run-gate.ps1
```

## UI Compatibility Contract

`LLMSTP-UI` launches this project through the CLI, scans the YAML config tree,
parses `LLMSTP_EVENT ` progress lines, and reads `results.json`.

Do not remove or rename these public surfaces without updating compatibility
tests and coordinating the UI adapter:

- CLI shape:
  `python -m llm_stp.cli_apps.main inference --config <dir> -e <endpoint> -a <attack> -j <judges> -i <csv> -o <dir> --progress-events`
- Config roots:
  `llm_stp/config/{tasks,attacks,endpoints,judges}`
- Progress event prefix:
  `LLMSTP_EVENT `
- Result shape:
  `{ "config": ..., "results": [...] }`

## Repository Hygiene

Do not commit local model weights, API keys, generated results, cache files,
build output, or `.env` files. Commit only source, config presets, tests,
documentation, and small example inputs.
