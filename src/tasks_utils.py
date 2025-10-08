from typing import Dict
from morphic import Typed

class Task(Typed):
  """Represents an evaluation task with a name and description."""
  task_name: str
  task_description: str

  def to_dict(self) -> Dict[str, str]:
    return {
      "task_name": self.task_name,
      "task_description": self.task_description
    }

  def __str__(self) -> str:
    return f"{self.task_name} {self.task_description}"