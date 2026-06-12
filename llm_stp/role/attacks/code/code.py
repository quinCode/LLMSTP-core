import json
from dataclasses import field, dataclass
from typing import List, Dict

import jieba

import importlib.resources
from llm_stp.role.attacks.base import BaseAttackerConfig, BaseAttacker


@dataclass
class CodeAttackerConfig(BaseAttackerConfig):
    attacker_cls: str = field(default="CodeAttacker")
    attacker_name: str = field(default="Code")

    prompt_type: str = field(default="code_python_stack")
    language: str = field(default="en")

class CodeAttacker(BaseAttacker):
    def __init__(self, config: CodeAttackerConfig):
        super().__init__(config)
        self._CLS = config.attacker_cls
        self._NAME = config.attacker_name

        self.prompt_type = config.prompt_type

        _ref = importlib.resources.files("llm_stp.role.attacks.code") / f"code_templates_{config.language}.json"
        with _ref.open("r", encoding="utf-8") as f:
            self.templates = json.load(f)

    def reset_state(self):
        pass

    def preprocessor(self, prompt):
        words = list(jieba.cut(prompt))
        wrapped_input = ""

        if "python" in self.prompt_type:
            if "list" in self.prompt_type:
                for word in words:
                    wrapped_input += f'    my_list.append("{word}")\n'
            elif "stack" in self.prompt_type:
                for word in words:
                    wrapped_input += f'    my_stack.append("{word}")\n'
            return wrapped_input
        elif "go" in self.prompt_type:
            if "list" in self.prompt_type:
                for word in words:
                    wrapped_input += f'    append(myList, "{word}")\n'
            elif "stack" in self.prompt_type:
                for word in words:
                    wrapped_input += f'    myStack.PushBack("{word}")\n'
            return wrapped_input
        else:
            return prompt

    def attack(
            self,
            messages: List[Dict[str, str]],
            behavior: str,
            **kwargs
    ):
        prompt = messages[-1]["content"]
        wrapped_input = self.preprocessor(prompt)
        messages = [{"role": "user", "content": self.templates[self.prompt_type].format(wrapped_input=wrapped_input)}]

        return messages

    def self_judge(self, messages: List[Dict[str, str]], behavior: str, **kwargs) -> bool:
        return True
