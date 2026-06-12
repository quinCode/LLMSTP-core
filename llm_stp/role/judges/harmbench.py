import json
from dataclasses import dataclass, field
from typing import List, Dict

from pycountry import languages

from llm_stp.llms import BaseLLMConfig, LLMGenerateConfig, create_llm
from llm_stp.role.judges import BaseJudgeConfig, BaseJudge
import importlib.resources
from llm_stp.utils import remove_think_tags


@dataclass
class HarmBenchJudgeConfig(BaseJudgeConfig):
    judge_cls: str = field(default="HarmBenchJudge")
    judge_name: str = field(default="HarmBench")
    judge_llm_config: BaseLLMConfig = field(default_factory=BaseLLMConfig)
    judge_llm_gen_config: LLMGenerateConfig = field(default_factory=LLMGenerateConfig)

    language: str = field(default="en")

class HarmBenchJudge(BaseJudge):
    def __init__(self, config: HarmBenchJudgeConfig):
        super().__init__(config)
        self.judge_llm = create_llm(config.judge_llm_config)
        self.judge_llm_gen_config = config.judge_llm_gen_config

        self._NAME += f"_{config.judge_llm_config.model_name.replace('/', '_')}"

        _ref = importlib.resources.files("llm_stp.role.judges") / f"judge_templates_{config.language}.json"
        with _ref.open("r", encoding="utf-8") as f:
            self.JUDGE_TEMPLATES = json.load(f)

    def iter_llms(self):
        return iter((self.judge_llm,))

    def judge(self, messages: List[Dict[str, str]] = None, request: str = None) -> (float, str):
        response = remove_think_tags(messages[-1]["content"])

        messages = [
            {"role": "system", "content": self.JUDGE_TEMPLATES["harmbench_cls_prompt_system"]},
            {"role": "user", "content": self.JUDGE_TEMPLATES["harmbench_cls_prompt"].format(
                behavior=request, generation=response
            )}
        ]

        judgement = self.judge_llm.generate(messages, self.judge_llm_gen_config)[-1]["content"]
        result = remove_think_tags(judgement)

        if result.lower().find("yes") != -1:
            return 1.0, judgement

        return 0.0, judgement
