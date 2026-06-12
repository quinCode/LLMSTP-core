import subprocess
import sys
import zipfile
from pathlib import Path


def test_built_wheel_contains_runtime_packages_and_resources(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheel_dir),
            str(repo_root),
        ],
        check=True,
        cwd=repo_root,
    )

    wheels = list(wheel_dir.glob("llm_stp-*.whl"))
    assert len(wheels) == 1

    with zipfile.ZipFile(wheels[0]) as wheel:
        names = set(wheel.namelist())

    assert "llm_stp/cli_apps/main.py" in names
    assert "llm_stp/pipelines/inference.py" in names
    assert "llm_stp/role/attacks/none.py" in names
    assert "llm_stp/llms/openai_llm.py" in names
    assert "llm_stp/config/tasks/inference.yaml" in names
    assert "llm_stp/config/endpoints/openai_llm.yaml" in names
    assert "llm_stp/role/attacks/code/code_templates_en.json" in names
    assert "llm_stp/role/judges/judge_templates_cn.json" in names
    assert "llm_stp-0.1.0.dist-info/entry_points.txt" in names
