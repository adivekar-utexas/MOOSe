from abc import ABC, abstractmethod
from typing import Dict, List, Union

from morphic import Registry, Typed
from morphic.autoenum import AutoEnum

from .tasks_utils import Task


class PromptTemplate(Typed, Registry, ABC):
    _allow_subclass_override = True

    skeleton: str

    @abstractmethod
    def build(self) -> Dict:
        pass

    @abstractmethod
    def to_str(self) -> str:
        pass


class UniObjectivePromptTemplate(PromptTemplate):
    aliases = ["uni", "single"]
    instruction: str
    task: str

    def build(self) -> Dict[str, str]:
        return {"skeleton": self.skeleton, "instruction": self.instruction}

    def to_str(self) -> str:
        return (
            f"{self.skeleton}\n\n"
            f"## Task:\n {self.task}\n\n"
            f"## Instruction:\n {self.instruction}\n"
        )


class MultiObjectivePromptTemplate(PromptTemplate):
    aliases = ["multi", "multiple"]
    tasks: List[Task]
    instruction: Dict[str, str]

    def build(self) -> Dict[str, Union[str, List, Dict]]:
        return {
            "skeleton": self.skeleton,
            "tasks": [t.to_dict() for t in self.tasks],
            "instruction": self.instruction,
        }

    def to_str(self) -> str:
        tasks_str = "\n".join([f"- {str(t)}" for t in self.tasks])
        instr_str = "\n".join(f"{k} : {v}" for k, v in self.instruction.items())
        return (
            f"{self.skeleton.strip()}\n\n"
            f"## Tasks:\n {tasks_str}\n\n"
            f"## Instruction:\n {instr_str}\n"
        )


TemplateTypes = AutoEnum.create("TemplateTypes", ["UNI", "MULTI"])
