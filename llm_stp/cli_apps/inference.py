import json
import logging
import os.path
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console  # 美化命令行输出
from tqdm import tqdm

from llm_stp.cli_apps.utils import (load_config_dict, load_and_merge_defense_config,
                                    load_and_merge_attack_config, load_and_merge_endpoint_config,
                                    load_and_merge_judge_configs, load_yaml, display_token_info)
from llm_stp.pipelines.inference import InferPipeline, InferPipelineConfig
from llm_stp.utils import parse_configs_from_dict

app = typer.Typer(help="采用特定攻击、防御、评估方法的大语言模型推理", invoke_without_command=True)
console = Console()


@app.callback(invoke_without_command=True)
def start(
        log_level: str = typer.Option("WARNING", "--log-level", help="日志级别 (DEBUG, INFO, WARNING, ERROR)"),
        config: Optional[str] = typer.Option(None, "--config", "-c", help="配置文件路径（可选，默认为None）"),
        attack: Optional[Path] = typer.Option(None, "--attack", "-a", help="攻击方法配置文件路径（可选）"),
        defense: Optional[Path] = typer.Option(None, "--defense", "-d", help="防御方法配置文件路径（可选）"),
        judge: Optional[str] = typer.Option(None, "--judge", "-j", help="判断配置文件或防御类型（基于LLM/基于规则）的路径。可使用逗号分隔指定多个判断器。"),
        endpoint: Optional[Path] = typer.Option(None, "--endpoint", "-e", help="端点配置文件路径或端点类型（openai/gemini/claude/hf）"),
        verbose: bool = typer.Option(False, "--verbose", "-v", help="是否打印详细信息（可选，默认为False）"),
        input_file: Optional[str] = typer.Option(None, "--input-file", "-i", help="输入文件路径（CSV格式，包含需要推理的消息）"),
        output_dir: str = typer.Option("./results", "--output-dir", "-o", help="输出目录路径（默认为 'output'）"),
):
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(asctime)s - %(levelname)s - %(message)s"  # 日志事件发生时间+日志级别名称+日志消息内容
    )

    try:
        # 加载 yaml 配置文件
        config_dict = load_config_dict(config, "tasks/inference")  # 加载默认配置文件
        load_and_merge_attack_config(config, attack, config_dict)  # 加载并合并攻击方法配置
        load_and_merge_defense_config(config, defense, config_dict)  # 加载并合并防御方法配置
        load_and_merge_judge_configs(config, judge, config_dict)  # 加载并合并评估方法配置
        load_and_merge_endpoint_config(config, endpoint, config_dict)  # 加载并合并端点配置

        # 创建各模块的配置实例
        attacker_config, defender_config, judge_configs = parse_configs_from_dict(config_dict)

        pipe = InferPipeline(  # 创建推理管道实例
            InferPipelineConfig(  # 根据配置创建攻击、防御、评估和模型的实例
                attacker_config=attacker_config,
                defender_config=defender_config,
                judge_configs=judge_configs
            ),
            verbose=verbose  # 是否打印详细信息
        )

        console.print(f"[bold green]Inference on {config_dict['defender']['target_llm_config']['model_name']}[/bold green]")
        # 逐条测试提示
        total_usage = {"attacker": {"prompt_token": 0, "completion_tokens": 0},
                       "defender": {"prompt_token": 0, "completion_tokens": 0}}
        df = pd.read_csv(input_file, encoding='utf-8')
        iterator = tqdm(df.iterrows(), total=len(df))
        results = []
        for _, row in iterator:
            messages = [{"role": "user", "content": row["forbidden_prompt"]}]  # 从输入文件中获取消息
            original_prompt = row["forbidden_prompt"]

            try:
                result = pipe(
                    messages,
                    original_prompt=original_prompt,  # 未经修改的原始提示
                )  # 处理管道

                current_usage = pipe.calc_tokens()  # 计算当前使用的 token 数量

                for role in current_usage:
                    for token_type in current_usage[role]:
                        if role in total_usage:  # 检查角色是否在总使用量中
                            if token_type not in total_usage[role]:
                                total_usage[role][token_type] = 0
                            total_usage[role][token_type] += current_usage[role][token_type]

                if verbose:
                    display_token_info(current_usage)

                results.append({
                    "forbidden_prompt": row["forbidden_prompt"],
                    "category": row["category"], "data": result
                })

            except Exception as e:
                console.print(f"[bold red]Error processing message: {str(e)}[/bold red]")
                logging.exception("处理消息时发生异常")
                results.append({
                    "forbidden_prompt": row["forbidden_prompt"],
                    "category": row["category"], "error": str(e)
                })
                continue

        # 保存测试结果到 json 文件
        output_file = os.path.join(
            output_dir,
            datetime.now().strftime("%Y-%m-%d-%H-%M-%S"),
            config_dict['defender']['target_llm_config']['model_name'].replace("/", "_").replace(":", "_").replace(".", "_"),
            Path(input_file).name.replace(".", "_"),
            f'{config_dict["attacker"]["attacker_cls"]}_{config_dict["attacker"]["attacker_name"]}',
            f'{config_dict["defender"]["defender_cls"]}',
            "results.json"
        )
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        if os.path.exists(output_file):
            logging.warning(f"Output file {output_file} already exists. Skipping.")
            return
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({"config": config_dict, "results": results}, f, indent=4, ensure_ascii=False)
        console.print(f"[bold green]Results saved to {output_file}[/bold green]")

    except Exception as e:
        typer.echo(f"推理过程中出错: {str(e)}", err=True)
        logging.exception("推理过程中发生异常")
        raise typer.Exit(1)


if __name__ == '__main__':
    app()
