from typing import Dict, Union

class Task:
  """Represents an evaluation task with a name and description."""
  def __init__(self, task_name: str, task_description: str):
    self.task_name = task_name
    self.task_description = task_description

  def to_dict(self) -> Dict[str, str]:
    return {
      "task_name": self.task_name,
      "task_description": self.task_description
    }

  def __str__(self) -> str:
    return f"{self.task_name} {self.task_description}"