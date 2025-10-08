from typing import List, Dict, Union
from abc import ABC, abstractmethod
from morphic.registry import Registry
from morphic.autoenum import AutoEnum
from lib.utils.tasks_utils import Task


class PromptTemplate(Registry, ABC):
  def __init__(self, skeleton: str):
    self.skeleton = skeleton

  @abstractmethod
  def build(self) -> Dict:
    pass

  @abstractmethod
  def to_str(self) -> str:
    pass


class UniObjectivePromptTemplate(PromptTemplate):
  aliases = ["uni", "single"]

  def __init__(self, skeleton: str, instruction: str, task: str):
    super().__init__(skeleton)
    self.instruction = instruction
    self.task = task

  def build(self) -> Dict[str, str]:
    return {
      "skeleton": self.skeleton,
      "instruction": self.instruction
    }

  def to_str(self) -> str:
    return (
      f"{self.skeleton}\n\n"
      f"## Task:\n {self.task}\n\n"
      f"## Instruction:\n {self.instruction}\n"
    )


class MultiObjectivePromptTemplate(PromptTemplate):
  aliases = ["multi", "multiple"]

  def __init__(self, skeleton: str, tasks: List[Task], instruction: Dict[str, str]):
    """
    :param tasks: List of Task objects
    :param instruction: Dict mapping task_name -> instruction string
    """
    super().__init__(skeleton)
    self.tasks = tasks
    self.instruction = instruction

  def build(self) -> Dict[str, Union[str, List, Dict]]:
    return {
      "skeleton": self.skeleton,
      "tasks": [t.to_dict() for t in self.tasks],
      "instruction": self.instruction
    }

  def to_str(self) -> str:
    tasks_str = "\n".join([f"- {str(t)}" for t in self.tasks])
    instr_str = "\n".join(f"{k} : {v}" for k, v, in self.instruction.items())
    return (
      f"{self.skeleton.strip()}\n\n"
      f"## Tasks:\n {tasks_str}\n\n"
      f"## Instruction:\n {instr_str}\n"
    )

TemplateTypes = AutoEnum.create("TemplateTypes", ["UNI", "MULTI"])
