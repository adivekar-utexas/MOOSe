from typing import Dict, Optional, Literal
from morphic import MutableTyped

class Task(MutableTyped):
  """Represents an evaluation task with a name and description."""
  task_name: str
  task_description: str
  task_instruction : str
  task_type : Literal['min', 'max']

  def to_dict(self) -> Dict[str, str]:
    return {
      "task_name": self.task_name,
      "task_description": self.task_description,
      "task_instruction": self.task_instruction
    }

  def __str__(self) -> str:
    return f"Task name: {self.task_name}\nTask description: {self.task_description}\nTask instruction: {self.task_instruction}"