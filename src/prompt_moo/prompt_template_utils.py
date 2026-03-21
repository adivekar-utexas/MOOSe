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

        The instruction dict (which the optimizer updates each step) is the
        single source of per-task guidance.  Task names are listed once; the
        frozen ``task_description`` is deliberately omitted to avoid competing
        with the mutable instruction.

        Returns:
            Formatted prompt string with skeleton and per-task instructions.
        """
        task_names = [t.task_name for t in self.tasks]
        if len(task_names) == 1:
            tasks_header = f"## Task: {task_names[0]}"
        else:
            tasks_header = "## Tasks: " + ", ".join(task_names)

        instr_lines = []
        for task_name, instr_text in self.instruction.items():
            instr_lines.append(f"- {task_name}: {instr_text}")
        instr_str = "\n".join(instr_lines)

        return (
            f"{self.skeleton.strip()}\n\n"
            f"{tasks_header}\n\n"
            f"## Instructions:\n{instr_str}\n"
        )

    def to_template_str(self) -> str:
        """Render the prompt template with placeholders instead of real data.

        Used by optimizer meta-prompts so the optimizer LLM can see the full
        structure of the prompt the task LLM receives, without exposing actual
        data points (which would cause overfitting).

        Returns:
            Template string with ``{input_col_name}`` placeholders for data.
        """
        prompt_body = self.to_str()
        prompt_body += "\n## Sample Point\n"
        prompt_body += "(input data will be inserted here)\n"
        return prompt_body


TemplateTypes = AutoEnum.create("TemplateTypes", ["UNI", "MULTI"])
