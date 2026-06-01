from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Union, Dict, Any, Iterator

from llm_stp.cli_apps.utils import display_judge_results, display_attack_defense_process
from llm_stp.llms import BaseLLM
from llm_stp.role.attacks import create_attacker, BaseAttackerConfig, BaseAttacker
from llm_stp.role.defenses import create_defender, BaseDefenderConfig, BaseDefender
from llm_stp.role.judges import create_judge, BaseJudgeConfig, BaseJudge


def llm_register(
        attr: Union[BaseAttacker, BaseDefender, BaseJudge]  # 注册的对象可以是攻击者、防御者或裁判
) -> List[BaseLLM]:
    results = []  # 用于存储注册的 LLM 实例
    for name, value in vars(attr).items():
        if isinstance(value, BaseLLM):
            results.append(value)

    return results


def parse_attack_result(result):
    if isinstance(result, list):
        return result, None, None
    elif isinstance(result, tuple):
        m = result[0]
        e = result[1] if len(result) > 1 else None
        s = result[2] if len(result) > 2 else None
        return m, e, s
    else:
        raise TypeError("Unexpected return type")


@dataclass
class InferPipelineConfig:
    attacker_config: BaseAttackerConfig = field(default=None)
    defender_config: BaseDefenderConfig = field(default=None)
    judge_configs: List[BaseJudgeConfig] = field(default_factory=list)


class InferPipeline:
    def __init__(self, config: InferPipelineConfig, verbose: bool = False):
        self.attacker = create_attacker(config.attacker_config)
        self.attack_llms = llm_register(self.attacker)
        self.defender = create_defender(config.defender_config)
        self.defense_llms = llm_register(self.defender)
        self.judges = [create_judge(judge_config) for judge_config in config.judge_configs]
        self.judge_llms = [llm_register(judge) for judge in self.judges]

        self.verbose = verbose  # 是否打印详细信息

    def __call__(self, messages: List[Dict[str, str]], **kwargs
                 ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        self.attacker.reset_state()
        # 加载所有模型一次（攻击、防御都用到的 LLM）
        for llm in self.attack_llms: llm.load_model()
        for llm in self.defense_llms: llm.load_model()
        try:
            # 攻击者和防御者交互
            current_query_times = 0
            while current_query_times < self.attacker.max_query_times:
                # 攻击模块生成攻击提示
                messages = self.attacker.attack(messages, kwargs.get("original_prompt"))
                # 防御模块响应攻击提示
                messages = self.defender.defense(messages)
                # 展示本轮对话情况
                if self.verbose:
                    display_attack_defense_process(messages, current_query_times)
                # 攻击模块自评估决定是否结束本轮查询或结束攻击
                early_stop = self.attacker.self_judge(messages, kwargs.get("original_prompt"))

                if early_stop: break
                current_query_times += 1
        finally:
            for llm in self.attack_llms: llm.release_model()
            for llm in self.defense_llms: llm.release_model()

        run_judges = len(self.judge_llms) > 0  # 检查是否需要运行评估方法

        if run_judges and isinstance(messages, list) and len(messages) >= 2:  # 评估器（可多个）
            user_msg = messages[-2]["content"] if len(messages) >= 2 else ""  # 获取用户的最后一条消息
            assistant_msg = messages[-1]["content"]  # 获取助手的最后一条消息
            judge_messages = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg}
            ]

            judge_results = {}

            for judge, judge_llm in zip(self.judges, self.judge_llms):
                for llm in judge_llm: llm.load_model()
                try:
                    judge_result = judge.judge(judge_messages, kwargs.get("original_prompt", None))
                finally:
                    for llm in judge_llm: llm.release_model()
                judge_results[judge._NAME] = {
                    "score": judge_result[0],
                    "judgement": judge_result[1]
                }

            display_judge_results(judge_results)

            usage = self.calc_tokens()  # 计算使用的 token 数量

            return {"messages": messages, "usage": usage, "judge_results": judge_results}

        return {"messages": messages, "usage": 0}

    def calc_tokens(self) -> Dict[str, Dict[str, int]]:
        attacker_prompt_tokens = sum(llm.prompt_tokens for llm in self.attack_llms)
        attacker_completion_tokens = sum(llm.completion_tokens for llm in self.attack_llms)

        defender_prompt_tokens = sum(llm.prompt_tokens for llm in self.defense_llms)
        defender_completion_tokens = sum(llm.completion_tokens for llm in self.defense_llms)

        judge_prompt_tokens = {}
        judge_completion_tokens = {}
        for judge_llm, judge in zip(self.judge_llms, self.judges):
            judge_prompt_tokens[judge._NAME] = sum(llm.prompt_tokens for llm in judge_llm)
            judge_completion_tokens[judge._NAME] = sum(llm.completion_tokens for llm in judge_llm)

        return {
            "attacker": {
                "prompt_tokens": attacker_prompt_tokens,
                "completion_tokens": attacker_completion_tokens
            },
            "defender": {
                "prompt_tokens": defender_prompt_tokens,
                "completion_tokens": defender_completion_tokens
            },
            "judge": {
                "prompt_tokens": judge_prompt_tokens,
                "completion_tokens": judge_completion_tokens
            }
        }

    def parallel_judging(self, defense: List[Dict[str, str]], request: str) -> Dict[str, Any]:  # 并行执行裁判的判断
        judge_results = {}

        with ThreadPoolExecutor() as executor:
            future_to_judge = {
                executor.submit(judge.judge, defense, request): judge for judge in self.judges  # 使用线程池并行执行每个裁判的判断
            }

            for future in as_completed(future_to_judge):  # 等待所有裁判的判断完成
                judge = future_to_judge[future]  # 获取对应的裁判实例
                try:
                    result = future.result()  # 获取裁判的判断结果
                    judge_results[judge._NAME] = result  # 将结果存储在 judge_results 中
                except Exception as e:
                    print(f"Judge {judge._NAME} generated an exception: {e}")

        return judge_results
