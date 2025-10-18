"""
Prompt Optimizer: Transforms gradients into updated prompt.

This is Step 4 of the optimization pipeline.
"""

import json
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union

from morphic import Registry, Typed

from .data_structures import Task, TextGradient
from .llm_workers import LLMWorkerPool
from .prompt_template_utils import PromptTemplate
from .prompt_trajectory import PromptTrajectory

class PromptOptimizer(Typed, Registry, ABC):
    """Transforms gradients into updated prompt.

    This is a transformer component that generates new prompts from gradients.
    """

    _allow_subclass_override = True

    @abstractmethod
    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        """Generate new prompt from gradients.

        Args:
            gradients: Dict of gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            **kwargs: Algorithm-specific context

        Returns:
            New PromptTemplate with updated instructions
        """
        pass


class LLMBasedOptimizer(PromptOptimizer):
    """Use LLM to generate improved prompt."""

    aliases = ["llm-based", "meta-prompt"]

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        """Generate new prompt using LLM meta-optimization.

        Args:
            gradients: Gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            **kwargs: Unused

        Returns:
            New PromptTemplate with updated instructions
        """
        # Build meta-prompt
        meta_prompt = self._build_meta_prompt(gradients, current_prompt, tasks)

        # Call optimizer LLM
        try:
            responses = llm_pool.call_batch([meta_prompt])
            response = responses[0] if len(responses) > 0 else "{}"

            # Parse response into new instructions
            new_instructions = self._parse_instructions(response, tasks)

            # Update tasks with new instructions
            updated_tasks = []
            for task in tasks:
                if task.task_name in new_instructions:
                    updated_tasks.append(
                        Task(
                            task_name=task.task_name,
                            task_description=task.task_description,
                            task_instruction=new_instructions[task.task_name],
                        )
                    )
                else:
                    updated_tasks.append(task)

            # Create new prompt template
            return PromptTemplate.of(
                "multi",
                skeleton=current_prompt.skeleton,
                instruction=new_instructions,
                tasks=updated_tasks,
            )
        except Exception:
            # On error, return current prompt unchanged
            return current_prompt

    def _build_meta_prompt(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
    ) -> str:
        """Build meta-prompt for optimization.

        Args:
            gradients: Gradients to incorporate
            current_prompt: Current prompt template
            tasks: List of tasks

        Returns:
            Meta-prompt string
        """
        prompt = """You are a meta-optimizer that improves prompts based on feedback.

Current prompt instructions:
"""
        prompt += current_prompt.to_str()
        prompt += "\n\nImprovement suggestions:\n"

        for task_key, grad_list in gradients.items():
            task_name = task_key if isinstance(task_key, str) else ", ".join(task_key)
            prompt += f"\nFor task '{task_name}':\n"
            for grad in grad_list:
                prompt += f"- {grad.gradient_text}\n"

        task_names = [t.task_name for t in tasks]
        prompt += f"""
Based on these suggestions, generate improved instructions for each task.

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
    "{task_names[0] if len(task_names) > 0 else "task1"}": "improved instruction",
    ...
  }}
}}

Use these exact task names: {", ".join(task_names)}
"""
        return prompt

    def _parse_instructions(self, response: str, tasks: List[Task]) -> Dict[str, str]:
        """Parse instructions from LLM response.

        Args:
            response: Raw LLM response
            tasks: List of tasks

        Returns:
            Dict mapping task names to new instructions
        """
        # Extract JSON from response
        start = response.find("{")
        end = response.rfind("}") + 1

        if start == -1 or end == 0:
            # No JSON found, return current instructions
            return {t.task_name: t.task_instruction for t in tasks}

        json_str = response[start:end]
        try:
            parsed = json.loads(json_str)

            # Handle different response formats
            if "instructions" in parsed and isinstance(parsed["instructions"], dict):
                return parsed["instructions"]
            elif isinstance(parsed, dict):
                # Assume top-level keys are task names
                return parsed
            else:
                return {t.task_name: t.task_instruction for t in tasks}
        except json.JSONDecodeError:
            return {t.task_name: t.task_instruction for t in tasks}


class OPROOptimizer(PromptOptimizer):
    """OPRO-specific: Use top-k trajectory."""

    aliases = ["opro"]

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        trajectory: PromptTrajectory,
        **kwargs,
    ) -> PromptTemplate:
        """Generate new prompt using OPRO's top-k trajectory approach.

        Args:
            gradients: Gradients (used for scores in OPRO)
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            **kwargs: Must contain 'trajectory' for top-k tracking

        Returns:
            New PromptTemplate with updated instructions
        """
        # Get trajectory from kwargs
        trajectory = kwargs.get("trajectory")

        # Build meta-prompt with top-k
        top_k_str = ""
        if trajectory is not None and len(trajectory) > 0:
            top_k_str = trajectory.get_top_k_str()

        task_names = [t.task_name for t in tasks]

        meta_prompt = f"""Generate improved instructions in JSON format, based on the previous performances:

{top_k_str}

Task names: {", ".join(task_names)}

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
    "{task_names[0] if len(task_names) > 0 else "task1"}": "improved instruction",
    ...
  }}
}}

DO NOT include any explanations or text outside the JSON.
"""

        try:
            responses = llm_pool.call_batch([meta_prompt])
            response = responses[0] if len(responses) > 0 else "{}"

            new_instructions = self._parse_json(response)

            # Ensure all tasks have instructions
            for task in tasks:
                if task.task_name not in new_instructions:
                    new_instructions[task.task_name] = task.task_instruction

            # Create updated tasks
            updated_tasks = [
                Task(
                    task_name=task.task_name,
                    task_description=task.task_description,
                    task_instruction=new_instructions.get(
                        task.task_name, task.task_instruction
                    ),
                )
                for task in tasks
            ]

            return PromptTemplate.of(
                "multi",
                skeleton=current_prompt.skeleton,
                instruction=new_instructions,
                tasks=updated_tasks,
            )
        except Exception:
            # On error, return current prompt
            return current_prompt

    def _parse_json(self, response: str) -> Dict[str, str]:
        """Parse JSON response from LLM.

        Args:
            response: Raw LLM response

        Returns:
            Dict of instructions
        """
        start = response.find("{")
        end = response.rfind("}") + 1

        if start == -1 or end == 0:
            return {}

        json_str = response[start:end]
        try:
            parsed = json.loads(json_str)
            if "instructions" in parsed and isinstance(parsed["instructions"], dict):
                return parsed["instructions"]
            elif isinstance(parsed, dict):
                return parsed
            else:
                return {}
        except json.JSONDecodeError:
            return {}
