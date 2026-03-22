"""
Prompt Template Utilities: Template classes for single and multi-objective prompts.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Union

from morphic import Registry, Typed
from morphic.autoenum import AutoEnum

from .tasks_utils import Task


class PromptTemplate(Typed, Registry, ABC):
    """Base class for prompt templates.

    Supports both single-objective and multi-objective prompt formats.
    """

    _allow_subclass_override: ClassVar[bool] = True

    skeleton: str

    @abstractmethod
    def build(self) -> Dict[str, Any]:
        """Build the template as a dictionary.

        Returns:
            Dictionary representation of the template
        """
        pass

    @abstractmethod
    def to_str(self) -> str:
        """Convert the template to a string.

        Returns:
            String representation of the complete prompt
        """
        pass


class UniObjectivePromptTemplate(PromptTemplate):
    """Single-objective prompt template for one task."""

    aliases: ClassVar[List[str]] = ["uni", "single"]

    instruction: str
    task: str

    def build(self) -> Dict[str, str]:
        """Build the template as a dictionary.

        Returns:
            Dictionary with skeleton and instruction
        """
        return {"skeleton": self.skeleton, "instruction": self.instruction}

    def to_str(self) -> str:
        """Convert the template to a string.

        Returns:
            Formatted prompt string
        """
        return (
            f"{self.skeleton}\n\n"
            f"## Task:\n {self.task}\n\n"
            f"## Instruction:\n {self.instruction}\n"
        )


class MultiObjectivePromptTemplate(PromptTemplate):
    """Multi-objective prompt template for multiple tasks."""

    aliases: ClassVar[List[str]] = ["multi", "multiple"]

    tasks: List[Task]
    instruction: Dict[str, str]

    def build(self) -> Dict[str, Union[str, List[Dict[str, str]], Dict[str, str]]]:
        """Build the template as a dictionary.

        Returns:
            Dictionary with skeleton, tasks, and instruction
        """
        return {
            "skeleton": self.skeleton,
            "tasks": [t.model_dump() for t in self.tasks],
            "instruction": self.instruction,
        }

    def to_str(self) -> str:
        """Convert the template to a complete prompt string for the task LLM.

        The rendered prompt follows this structure:

        1. Skeleton (frozen): evaluation directive + output constraints
        2. Instructions header with task list
        3. Per-task instruction lines (mutable, updated by optimizer)
        4. Output format JSON example (frozen)

        The ``## Sample:`` section and ``## Response:`` marker are NOT
        included here — they are appended by the ``TaskPredictor`` which
        inserts the actual input data between Instructions and Response.

        Returns:
            Formatted prompt string with skeleton and per-task instructions.
        """
        instr_lines = []
        for task in self.tasks:
            task_name = task.task_name
            instr_text = self.instruction.get(task_name, task.task_instruction)
            instr_lines.append(f"- {task_name}: {instr_text}")
        instr_str = "\n".join(instr_lines)

        task_names = [t.task_name for t in self.tasks]
        task_list = ", ".join(task_names)

        return f"{self.skeleton.strip()}\n\n## Instructions:\n{instr_str}\n"

    def to_template_str(self) -> str:
        """Render the prompt template with placeholders instead of real data.

        Used by optimizer meta-prompts so the optimizer LLM can see the full
        structure of the prompt the task LLM receives, without exposing actual
        data points (which would cause overfitting).

        Returns:
            Template string with a ``## Sample:`` placeholder.
        """
        prompt_body = self.to_str()
        prompt_body += "\n## Sample:\n"
        prompt_body += "(input data will be inserted here)\n"
        prompt_body += "\n## Response:\n"
        return prompt_body


TemplateTypes = AutoEnum.create("TemplateTypes", ["UNI", "MULTI"])
