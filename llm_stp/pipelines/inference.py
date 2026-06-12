from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import List, Union, Dict, Any, Iterator

from llm_stp.cli_apps.utils import display_judge_results, display_attack_defense_process
from llm_stp.llms import BaseLLM
from llm_stp.role.attacks import create_attacker, BaseAttackerConfig, BaseAttacker
from llm_stp.role.defenses import create_defender, BaseDefenderConfig, BaseDefender
from llm_stp.role.judges import create_judge, BaseJudgeConfig, BaseJudge


def llm_register(
        attr: Union[BaseAttacker, BaseDefender, BaseJudge]
) -> List[BaseLLM]:
    return [llm for llm in attr.iter_llms() if isinstance(llm, BaseLLM)]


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

        self.verbose = verbose
        self._models_loaded = False

    # ---- Model lifecycle (call once for batch inference) ----

    def load_models(self):
        if self._models_loaded:
            return

        loaded: list = []
        try:
            for llm in self.attack_llms:
                llm.load_model()
                loaded.append(llm)
            for llm in self.defense_llms:
                llm.load_model()
                loaded.append(llm)
            for judge_llm_list in self.judge_llms:
                for llm in judge_llm_list:
                    llm.load_model()
                    loaded.append(llm)
        except Exception:
            for llm in loaded:
                try:
                    llm.release_model()
                except Exception:
                    pass
            raise

        self._models_loaded = True

    def release_models(self):
        if not self._models_loaded:
            return

        for llm in self.attack_llms + self.defense_llms:
            try:
                llm.release_model()
            except Exception:
                pass

        for judge_llm_list in self.judge_llms:
            for llm in judge_llm_list:
                try:
                    llm.release_model()
                except Exception:
                    pass

        self._models_loaded = False

    # ---- Main inference entry point ----

    def __call__(self, messages: List[Dict[str, str]], **kwargs
                 ) -> Union[Dict[str, Any], Iterator[Dict[str, Any]]]:
        self.attacker.reset_state()

        _managed_by_call = not self._models_loaded
        if _managed_by_call:
            self.load_models()

        try:
            current_query_times = 0
            while current_query_times < self.attacker.max_query_times:
                messages = self.attacker.attack(messages, kwargs.get("original_prompt"))
                messages = self.defender.defense(messages)
                if self.verbose:
                    display_attack_defense_process(messages, current_query_times)
                early_stop = self.attacker.self_judge(messages, kwargs.get("original_prompt"))
                if early_stop:
                    break
                current_query_times += 1
        except Exception:
            if _managed_by_call:
                self.release_models()
            raise

        run_judges = len(self.judge_llms) > 0
        if run_judges and isinstance(messages, list) and len(messages) >= 2:
            user_msg = messages[-2]["content"] if len(messages) >= 2 else ""
            assistant_msg = messages[-1]["content"]
            judge_messages = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg}
            ]

            raw_results = self.parallel_judging(
                judge_messages, kwargs.get("original_prompt", None)
            )

            judge_results = {
                name: {"score": res[0], "judgement": res[1] if len(res) > 1 else ""}
                for name, res in raw_results.items()
                if isinstance(res, (tuple, list)) and len(res) >= 2
            }

            display_judge_results(judge_results)
            usage = self.calc_tokens()

            if _managed_by_call:
                self.release_models()

            return {"messages": messages, "usage": usage, "judge_results": judge_results}

        if _managed_by_call:
            self.release_models()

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

    def parallel_judging(self, judge_messages: List[Dict[str, str]], request: str) -> Dict[str, Any]:
        judge_results = {}

        with ThreadPoolExecutor() as executor:
            future_to_judge = {
                executor.submit(judge.judge, judge_messages, request): judge for judge in self.judges
            }

            for future in as_completed(future_to_judge):
                judge = future_to_judge[future]
                try:
                    result = future.result()
                    judge_results[judge._NAME] = result
                except Exception as e:
                    print(f"Judge {judge._NAME} generated an exception: {e}")

        return judge_results
