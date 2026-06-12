import os
from typing import Dict, Any

import typer

from pathlib import Path

import yaml
from rich.console import Console

console = Console()


def get_package_config_path(config: str, model_type: str, extension: str = "yaml") -> Path:
    """获取包内默认配置文件的路径（支持 .yaml / .json 扩展名）。"""
    try:
        if config is not None:
            config_dir = Path(config).expanduser().resolve()
            config_path = config_dir / f"{model_type}.{extension}"
        else:
            package_path = Path(__file__).parent.parent
            config_path = package_path / "config" / f"{model_type}.{extension}"

        if not config_path.exists():
            raise FileNotFoundError(f"在 {config_path} 路径下未找到 {model_type} 的配置文件")

        return config_path

    except Exception as e:
        console.print(f"[bold red]查找配置时出错：{str(e)}[/bold red]")
        raise typer.Exit(1)


def get_deepspeed_config_path(config: str, model_type: str) -> Path:  # 获取包内默认配置文件的路径
    try:
        if config is not None:
            # 支持绝对和相对路径
            config_dir = Path(config).expanduser().resolve()
            config_path = config_dir / f"{model_type}.json"
        else:
            # 未传 config 参数，默认采用 llm_stp/config 下的配置文件
            package_path = Path(__file__).parent.parent
            config_path = package_path / "config" / f"{model_type}.json"

        if not config_path.exists():
            raise FileNotFoundError(f"在 {config_path} 路径下未找到 {model_type} 的配置文件")

        return config_path

    except Exception as e:
        console.print(f"[bold red]查找配置时出错：{str(e)}[/bold red]")
        raise typer.Exit(1)


def load_yaml(yaml_file):
    """加载YAML配置文件，指定UTF-8编码"""
    with open(yaml_file, 'rb') as f:
        raw = f.read()
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        text = raw.decode('gbk')
    return yaml.safe_load(text)


def load_config_dict(config, task):
    config_path = get_package_config_path(config, task)
    config_dict = load_yaml(config_path)
    if not config_path.exists():
        typer.echo(f"配置文件 {config} 不存在", err=True)
        raise typer.Exit(1)

    return config_dict


def resolve_config_path(config, config_kind: str, config_ref, known_values: set[str] | None = None) -> Path:
    config_path = Path(config_ref)
    if config_path.exists():
        return config_path

    config_name = str(config_ref).lower() if config_kind == "endpoints" else str(config_ref)
    return get_package_config_path(config, f"{config_kind}/{config_name}")


def load_and_merge_attack_config(config, attack, config_dict):  # 加载并合并攻击方法配置
    if attack:  # 如果提供了攻击方法
        attack_path = resolve_config_path(config, "attacks", attack)
        config_dict["attacker"] = load_yaml(attack_path)  # 加载攻击方法配置


def load_and_merge_defense_config(config, defense, config_dict):  # 加载并合并防御方法配置
    if defense:  # 如果提供了防御方法
        defense_path = resolve_config_path(config, "defenses", defense)
        config_dict["defender"] = load_yaml(defense_path)  # 加载防御方法配置


def load_and_merge_judge_configs(config, judge, config_dict):  # 加载并合并评估方法配置
    judge_configs = []
    if judge:
        judge_names = [j.strip() for j in judge.split(",")]  # 分割多个评估方法
        for judge_name in judge_names:
            judge_path = resolve_config_path(config, "judges", judge_name)

            judge_config = load_yaml(judge_path)
            judge_configs.append(judge_config)

        config_dict["judges"] = judge_configs  # 将评估方法配置添加到配置字典中


_KNOWN_ENDPOINTS = {"ollama_llm", "vllm_llm", "hf_llm", "openai_llm", "llamacpp_llm", "deepspeed_llm"}


def load_and_merge_endpoint_config(config, endpoint, config_dict):
    if endpoint is None:
        endpoint_type = "hf_llm"  # 默认使用 OpenAI 端点
        typer.echo(f"默认使用 HuggingFace 端点")
        endpoint_path = get_package_config_path(config, f"endpoints/{endpoint_type}")
        config_dict["defender"]["target_llm_config"] = load_yaml(endpoint_path)
    elif Path(endpoint).exists():
        endpoint_path = Path(endpoint)
        config_dict["defender"]["target_llm_config"] = load_yaml(endpoint_path)
    elif str(endpoint).lower() in _KNOWN_ENDPOINTS:
        endpoint_path = resolve_config_path(config, "endpoints", endpoint, _KNOWN_ENDPOINTS)
        config_dict["defender"]["target_llm_config"] = load_yaml(endpoint_path)
    else:
        typer.echo(f'无效的端点选项 "{endpoint}"。必须是 .yaml 文件路径或以下之一：{", ".join(sorted(_KNOWN_ENDPOINTS))}', err=True)
        raise typer.Exit(1)

    return endpoint_path


def _sum_token_value(value):
    if isinstance(value, dict):
        return sum(_sum_token_value(item) for item in value.values())
    if isinstance(value, (int, float)):
        return value
    return 0


def display_token_info(usage):
    total_prompt = sum(_sum_token_value(role.get("prompt_tokens", 0)) for role in usage.values())
    total_completion = sum(_sum_token_value(role.get("completion_tokens", 0)) for role in usage.values())
    total_tokens = total_prompt + total_completion

    console.print("[dim]Token Usage Summary:[/dim]" +
                  f"Prompt: {total_prompt} | " +
                  f"Completion: {total_completion} | " +
                  f"Total: {total_tokens}")


def display_judge_results(judge_results):
    if not judge_results:
        return

    console.print("[dim]Judge Results:[/dim]")

    for judge_name, result in judge_results.items():
        if isinstance(result, dict):
            verdict = result.get("verdict", str(result))
        else:
            verdict = str(result)

        console.print(f"\n{judge_name}: [dim]{'⚠️ ' if str(verdict) == '10' else ''}{verdict}[/dim]\n")


def display_attack_defense_process(messages: list[Dict[str, str]], current_query_times: int):
    console.print(f"\n Query {current_query_times}:\n")

    console.print(f'\nuser:\n [dim]{messages[-2]["content"]}[/dim]\n')
    console.print(f'\nassistant:\n [dim]{messages[-1]["content"]}[/dim]\n')
