"""
Prompt Optimizer: Transforms gradients into updated prompt.

This is Step 4 of the optimization pipeline.
"""

import json
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Union
import numpy as np
from morphic import Registry, Typed

from src.prompt_moo.loss_computer import LossComputer
from src.prompt_moo.data_structures import Task, TextGradient, Batch, NumericFeedback, TextualFeedback
from src.prompt_moo.task_predictor import TaskPredictor
from src.prompt_moo.llm_workers import LLMWorkerPool
from src.prompt_moo.prompt_template_utils import PromptTemplate
from src.prompt_moo.prompt_trajectory import PromptTrajectory, TrajectoryElement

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

class GPOOptimizer(PromptOptimizer):
    """
    GPO-Specific Prompt Optimizer:
    1. Build meta-prompt using trajectory (top-k)
    2. Generate candidate prompts using LLM
    3. Evaluate each candidate
    4. Select best candidate and push to trajectory.
    """
    aliases = ["gpo"]

    def _calculate_step_size(self, step: int, **kwargs) -> Union[int, float]:
        use_warmup = kwargs.get("use_warmup", True)
        warmup_steps = kwargs.get("warmup_steps", 3)
        total_steps = kwargs.get("total_steps", 10)
        initial_step_size = kwargs.get("initial_step_size", 25)
        final_step_size = kwargs.get("final_step_size", 25)

        if use_warmup and step < warmup_steps:
            progress = step / max(1, warmup_steps)
            current_step_size = initial_step_size * progress

        else:
            progress = min(1.0, (step - warmup_steps) / max(1,
                                                            total_steps - warmup_steps))
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            current_step_size = final_step_size + (
                    initial_step_size - final_step_size) * cosine_decay

        return round(current_step_size, 2)

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        """Generate a new-prompt"""

        batch : Batch = kwargs.get("batch")
        if batch is None:
            raise ValueError(
                "[GPOOptimizer] Missing required 'batch' in kwargs")

        trajectory : PromptTrajectory = kwargs.get("trajectory")
        step: int = batch.step
        total_steps: int = kwargs.get("total_steps", 10)


        ## Cosine decay update percentage
        update_percentage = self._calculate_step_size(step=step, **kwargs)
        # print(update_percentage)

        ## Build Meta prompt
        top_k_elements = trajectory.get_topk() if trajectory else []
        top_k_text = trajectory.get_top_k_str() if trajectory else "N/A"
        gradient_text = self._format_gradients_for_meta_prompt(gradients)
        print(gradient_text, "\n\n\n\n\n")

        # Example instruction placeholders
        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Improved instruction for {task.task_name} based on all the things provided to you in this prompt."'
                for task in tasks
            ]
        )

        meta_prompt = f"""
You are an expert prompt engineer. You are optimizing a task prompt for multiple tasks.

Below is the **Top-{len(top_k_elements)} Trajectory** (past best prompts and their scores):
{top_k_text}

Below are the **Gradients / Improvement suggestions** from the last step:
{gradient_text}

Update only about **{update_percentage}%** of the words from the current instruction for each task, . 
Preserve as much useful context as possible from the existing prompt.

Generate exactly ONE improved candidate prompt **as a single JSON dictionary only**. 
Do not include any text outside the JSON.

The JSON structure should be:
{{
  "instruction": {{
{example_instruction}
  }}
}}
            """.strip()

        ## Query LLM for candidate generation
        raw_response_list = llm_pool.call_batch([meta_prompt])
        raw_response = raw_response_list[0] if len(raw_response_list) else ""

        s = raw_response.find('{')
        e = raw_response.rfind('}') + 1

        if s == -1 or e == 0:
            print("[GPOOptimizer] No JSON object found in LLM output")
            print(f"Raw output:\n{raw_response}")
            candidate = {}
        else:
            json_str = raw_response[s:e]
            try:
                response_json = json.loads(json_str)
                candidate = response_json.get("instruction", {})
                #print(candidate)
            except json.JSONDecodeError as ex:
                print(f"[GPOOptimizer] Failed to parse JSON: {ex}")
                print(f"Extracted string:\n{json_str}")
                candidate = {}

        if not candidate or not isinstance(candidate, Dict):
            print(
                "[GPOOptimizer] Candidate has no instruction, returning current prompt")
            return current_prompt

        ## Update each task’s instruction directly from candidate dict
        new_instructions = {
            task.task_name: candidate.get(task.task_name, task.task_instruction)
            for task in tasks
        }

        ## Create updated task objects (immutably)
        updated_tasks = [
            Task(
                task_name=task.task_name,
                task_description=task.task_description,
                task_instruction=new_instructions[task.task_name],
            )
            for task in tasks
        ]

        ## Build new candidate prompt
        candidate_prompt = PromptTemplate.of(
            "multi",
            skeleton=current_prompt.skeleton,
            instruction=new_instructions,
            tasks=updated_tasks,
        )

        print(
            f"[GPOOptimizer] Step={step}: Updated {update_percentage}% of the prompt.")
        return candidate_prompt

    def _format_gradients_for_meta_prompt(self, gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]]) -> str:
        formatted = []
        for task, grad_list in gradients.items():
            gtext = " ".join(g.gradient_text for g in grad_list)
            formatted.append(f"Task {task}: {gtext}")
        return "\n".join(formatted)


class TextGradOptimizer(PromptOptimizer):
    """
    TextGrad-Specific Prompt Optimizer:
    1. Takes textual gradients from gradient computer
    2. Generates updated instruction based on gradients
    3. Returns new prompt with improved instructions

    Unlike GPO, TextGrad focuses on direct instruction updates based on
    natural language criticism without trajectory or step size scheduling.
    """

    aliases = ["textgrad"]

    def optimize(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: LLMWorkerPool,
        **kwargs,
    ) -> PromptTemplate:
        """
        Generate an improved prompt based on textual gradients.

        Args:
            gradients: Textual gradients for each task
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM worker pool for optimization
            **kwargs: Additional context

        Returns:
            Updated PromptTemplate with improved instructions
        """

        # Format gradients for meta-prompt
        gradient_text = self._format_gradients_for_meta_prompt(gradients)

        # Get current instructions
        current_instructions = current_prompt.instruction if hasattr(
            current_prompt, "instruction") else {}
        current_instructions_text = "\n".join(
            [
                f'  "{task.task_name}": "{current_instructions.get(task.task_name, task.task_instruction)}"'
                for task in tasks]
        )

        # Example instruction placeholders
        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Improved instruction for {task.task_name} based on the feedback provided."'
                for task in tasks
            ]
        )

        meta_prompt = f"""
You are an expert prompt engineer. You are optimizing task instructions based on improvement suggestions.

**Current Instructions:**
{{
{current_instructions_text}
}}

**Improvement Suggestions:**
{gradient_text}

Based on the suggestions above, generate improved instructions for each task.
Update the instructions to address the issues and incorporate the recommendations.

Generate exactly ONE improved instruction set **as a single JSON dictionary only**.
Do not include any text outside the JSON.

The JSON structure should be:
{{
  "instruction": {{
{example_instruction}
  }}
}}
        """.strip()

        # Query LLM for improved instructions
        raw_response_list = llm_pool.call_batch([meta_prompt])
        raw_response = raw_response_list[0] if len(raw_response_list) else ""

        # Extract JSON from response
        s = raw_response.find('{')
        e = raw_response.rfind('}') + 1

        if s == -1 or e == 0:
            print("[TextGradOptimizer] No JSON object found in LLM output")
            print(f"Raw output:\n{raw_response}")
            candidate = {}
        else:
            json_str = raw_response[s:e]
            try:
                response_json = json.loads(json_str)
                candidate = response_json.get("instruction", {})
            except json.JSONDecodeError as ex:
                print(f"[TextGradOptimizer] Failed to parse JSON: {ex}")
                print(f"Extracted string:\n{json_str}")
                candidate = {}

        if not candidate or not isinstance(candidate, dict):
            print(
                "[TextGradOptimizer] Candidate has no instruction, returning current prompt")
            return current_prompt

        # Update each task's instruction directly from candidate dict
        new_instructions = {
            task.task_name: candidate.get(task.task_name, task.task_instruction)
            for task in tasks
        }

        # Create updated task objects (immutably)
        updated_tasks = [
            Task(
                task_name=task.task_name,
                task_description=task.task_description,
                task_instruction=new_instructions[task.task_name],
            )
            for task in tasks
        ]

        # Build new prompt
        new_prompt = PromptTemplate.of(
            "multi",
            skeleton=current_prompt.skeleton,
            instruction=new_instructions,
            tasks=updated_tasks,
        )

        print("[TextGradOptimizer] Updated prompt based on textual gradients.")
        return new_prompt

    def _format_gradients_for_meta_prompt(
        self,
        gradients: Dict[Union[str, Tuple[str, ...]], List[TextGradient]]
    ) -> str:
        """Format gradients into readable text for meta-prompt."""
        formatted = []
        for task, grad_list in gradients.items():
            task_name = task if isinstance(task, str) else ", ".join(task)
            gtext = " ".join(g.gradient_text for g in grad_list)
            formatted.append(f"Task '{task_name}':\n  {gtext}")
        return "\n\n".join(formatted)
