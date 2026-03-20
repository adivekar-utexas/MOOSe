"""
Prompt Optimizer: Transforms gradients into updated prompt.

This is Step 4 of the optimization pipeline.
"""

import json
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, List, Optional

import numpy as np
from morphic import Registry, Typed
from morphic.typed import format_exception_msg

from .config import promptmoo_config
from .data_structures import Batch, OptimizerResult, Task, TextGradient
from .llm_utils import apply_prompt_suffix
from .prompt_template_utils import PromptTemplate
from .prompt_trajectory import PromptTrajectory

# Export validator for use when creating LLM pools
__all__ = [
    "PromptOptimizer",
    "LLMBasedOptimizer",
    "OPROOptimizer",
    "GPOOptimizer",
    "TextGradOptimizer",
    "validate_optimizer_response",
]


def validate_optimizer_response(result: str, **context) -> bool:
    """Validator for optimizer responses - ensures valid JSON with instructions.

    Args:
        result: Raw LLM response text
        **context: Additional context (unused)

    Returns:
        True if response contains valid JSON with instructions, False otherwise
    """
    try:
        start = result.find("{")
        end = result.rfind("}") + 1
        if start == -1 or end == 0:
            return False
        json_str = result[start:end]
        parsed = json.loads(json_str)
        # Must have instructions key or be a dict of task names to instructions
        if isinstance(parsed, dict):
            if "instructions" in parsed or "instruction" in parsed:
                return True
            # Or it's a dict mapping task names to instructions
            if len(parsed) > 0 and all(isinstance(v, str) for v in parsed.values()):
                return True
        return False
    except (json.JSONDecodeError, ValueError):
        return False


class PromptOptimizer(Typed, Registry, ABC):
    """Transforms gradients into updated prompt.

    This is a transformer component that generates new prompts from gradients.

    Subclasses must implement:
    - create_meta_prompt(): Build the meta-prompt for the LLM
    - parse_meta_prompt_response(): Parse the LLM response into instructions
    """

    _allow_subclass_override: ClassVar[bool] = True

    @abstractmethod
    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> str:
        """Create meta-prompt for prompt optimization.

        Args:
            gradients: Dict of gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            **kwargs: Algorithm-specific context

        Returns:
            Meta-prompt string for the LLM
        """
        pass

    @abstractmethod
    def parse_meta_prompt_response(
        self, *, response: str, tasks: List[Task], **kwargs: Dict[str, Any]
    ) -> Dict[str, str]:
        """Parse LLM response into task instructions.

        Args:
            response: Raw LLM response text
            tasks: List of tasks
            **kwargs: Algorithm-specific context

        Returns:
            Dict mapping task names to new instructions

        Raises:
            ValueError: If parsing fails
        """
        pass

    def optimize(
        self,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        verbosity: int = 1,
        **kwargs: Dict[str, Any],
    ) -> OptimizerResult:
        """Generate new prompt from gradients.

        This default implementation:
        1. Creates meta-prompt using create_meta_prompt()
        2. Calls LLM
        3. Parses response using parse_meta_prompt_response()
        4. Creates new PromptTemplate

        Args:
            gradients: Dict of gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            llm_pool: LLM pool for optimization
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            **kwargs: Algorithm-specific context

        Returns:
            OptimizerResult containing new PromptTemplate, meta_prompt, and raw_response
        """
        # Build meta-prompt
        meta_prompt = self.create_meta_prompt(
            gradients=gradients,
            current_prompt=current_prompt,
            tasks=tasks,
            **kwargs,
        )

        # Call optimizer LLM with validator for parsing
        def _optimizer_validator(response_text: str) -> Dict[str, str]:
            return self.parse_meta_prompt_response(
                response=response_text, tasks=tasks, **kwargs
            )

        cfg = promptmoo_config.defaults
        prompts_to_send = apply_prompt_suffix([meta_prompt], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts_to_send,
            verbosity=verbosity,
            validator=_optimizer_validator,
        ).result(timeout=cfg.batch_invocation_timeout)
        if len(responses) == 0:
            raise ValueError(f"{self.__class__.__name__}: No responses from LLM")
        new_instructions = responses[0]

        if len(new_instructions) == 0:
            raise ValueError(
                f"{self.__class__.__name__}: Parsed instructions dict is empty"
            )

        # Update tasks with new instructions
        updated_tasks = []
        for task in tasks:
            new_instr = new_instructions.get(task.task_name)
            if new_instr is None:
                raise ValueError(
                    f"{self.__class__.__name__}: optimizer LLM did not produce "
                    f"instruction for task '{task.task_name}'. "
                    f"Received instructions for: {list(new_instructions.keys())}"
                )
            updated_tasks.append(
                Task(
                    task_name=task.task_name,
                    task_description=task.task_description,
                    task_instruction=new_instr,
                    gt_col=task.gt_col,
                )
            )

        # Create new prompt template
        new_prompt = PromptTemplate.of(
            "multi",
            skeleton=current_prompt.skeleton,
            instruction=new_instructions,
            tasks=updated_tasks,
        )

        return OptimizerResult(
            new_prompt=new_prompt,
            meta_prompt=meta_prompt,
            raw_response=str(new_instructions),
        )


class LLMBasedOptimizer(PromptOptimizer):
    """Use LLM to generate improved prompt."""

    aliases: ClassVar[List[str]] = ["llm-based", "meta-prompt"]

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> str:
        """Build meta-prompt for optimization.

        Args:
            gradients: Gradients to incorporate
            current_prompt: Current prompt template
            tasks: List of tasks
            **kwargs: Unused

        Returns:
            Meta-prompt string
        """
        prompt = """You are a meta-optimizer that improves prompts based on feedback.

Current prompt template:
"""
        prompt += current_prompt.to_str()
        prompt += "\n\nImprovement suggestions:\n"

        for task, grad_list in gradients.items():
            prompt += f"\nFor task '{task.task_name}':\n"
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

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        """Parse instructions from LLM response.

        Args:
            response: Raw LLM response
            tasks: List of tasks
            **kwargs: Unused

        Returns:
            Dict mapping task names to new instructions

        Raises:
            ValueError: If parsing fails
        """
        json_str = response.strip().replace("{{", "{").replace("}}", "}")
        start = json_str.find("{")
        end = json_str.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(f"No JSON found in response:\n{response}")

        json_str = (
            json_str[start:end]
            .replace("\n", " ")
            .strip()
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
        )
        try:
            parsed: Dict[str, Any] = json.loads(json_str)

            # Handle different response formats
            if "instructions" in parsed and isinstance(parsed["instructions"], dict):
                return parsed["instructions"]
            elif isinstance(parsed, dict):
                # Assume top-level keys are task names
                return parsed
            else:
                raise ValueError(f"Invalid response format: {response}")
        except Exception as e:
            raise ValueError(
                f"Failed to parse JSON: {format_exception_msg(e)}. Response:\n{response}\nExtracted string:\n{json_str}"
            )


class OPROOptimizer(PromptOptimizer):
    """OPRO-specific: Use top-k trajectory."""

    aliases: ClassVar[List[str]] = ["opro"]

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> str:
        """Create meta-prompt using OPRO's top-k trajectory approach.

        Args:
            gradients: Gradients (used for scores in OPRO)
            current_prompt: Current prompt template
            tasks: List of tasks
            **kwargs: Must contain 'trajectory' for top-k tracking

        Returns:
            Meta-prompt string
        """
        # Get trajectory from kwargs
        trajectory: Optional[PromptTrajectory] = kwargs.get("trajectory")
        if trajectory is None:
            raise ValueError("[OPROOptimizer] Missing required 'trajectory' in kwargs")

        # Build meta-prompt with top-k
        top_k_str: str = ""
        if len(trajectory) > 0:
            top_k_str = trajectory.get_top_k_str()

        task_names: List[str] = [t.task_name for t in tasks]

        meta_prompt = f"""
Generate improved instructions in JSON format, based on the previous performances:

{top_k_str}

The task LLM receives the following prompt template (the instruction section is what you are optimizing):
---
{current_prompt.to_template_str() if hasattr(current_prompt, "to_template_str") else current_prompt.to_str()}
---

Task names: {", ".join(task_names)}

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
    "{task_names[0]}": "improved instruction",
    ...
  }}
}}

DO NOT include any explanations or text outside the JSON.
"""
        return meta_prompt

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        """Parse JSON response from LLM.

        Args:
            response: Raw LLM response
            tasks: List of tasks
            **kwargs: Unused

        Returns:
            Dict of instructions

        Raises:
            ValueError: If parsing fails
        """
        json_str = response.strip().replace("{{", "{").replace("}}", "}")
        start = json_str.find("{")
        end = json_str.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(f"No JSON found in response:\n{response}")

        json_str = (
            json_str[start:end]
            .replace("\n", " ")
            .strip()
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
        )
        try:
            parsed: Dict[str, Any] = json.loads(json_str)
            if "instructions" in parsed and isinstance(parsed["instructions"], dict):
                return parsed["instructions"]
            elif isinstance(parsed, dict):
                return parsed
            else:
                raise ValueError(f"Invalid response format: {response}")
        except Exception as e:
            raise ValueError(
                f"Failed to parse JSON: {format_exception_msg(e)}. Response:\n{response}"
            )


class GPOOptimizer(PromptOptimizer):
    """
    GPO-Specific Prompt Optimizer:
    1. Build meta-prompt using trajectory (top-k)
    2. Generate candidate prompts using LLM
    3. Evaluate each candidate
    4. Select best candidate and push to trajectory.
    """

    aliases: ClassVar[List[str]] = ["gpo"]

    def _calculate_step_size(self, step: int, **kwargs: Dict[str, Any]) -> float:
        for required_key in (
            "use_warmup",
            "warmup_steps",
            "total_steps",
            "initial_step_size",
            "final_step_size",
        ):
            if required_key not in kwargs:
                raise ValueError(
                    f"GPOOptimizer._calculate_step_size requires '{required_key}' in kwargs"
                )
        use_warmup: bool = kwargs["use_warmup"]
        warmup_steps: int = kwargs["warmup_steps"]
        total_steps: int = kwargs["total_steps"]
        initial_step_size: int = kwargs["initial_step_size"]
        final_step_size: int = kwargs["final_step_size"]

        if use_warmup and step < warmup_steps:
            progress = (step + 1) / max(1, warmup_steps)
            current_step_size = initial_step_size * progress

        else:
            progress = min(
                1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)
            )
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            current_step_size = (
                final_step_size + (initial_step_size - final_step_size) * cosine_decay
            )

        return round(current_step_size, 2)

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> str:
        """Build GPO meta-prompt with trajectory and step-size scheduling.

        Args:
            gradients: Gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            **kwargs: Must contain 'batch' and 'trajectory'

        Returns:
            Meta-prompt string

        Raises:
            ValueError: If 'batch' is missing from kwargs
        """
        batch: Optional[Batch] = kwargs.get("batch")
        if batch is None:
            raise ValueError("[GPOOptimizer] Missing required 'batch' in kwargs")

        trajectory: Optional[PromptTrajectory] = kwargs.get("trajectory")
        if trajectory is None:
            raise ValueError("[GPOOptimizer] Missing required 'trajectory' in kwargs")
        step: int = batch.step

        ## Cosine decay update percentage
        update_percentage = self._calculate_step_size(step=step, **kwargs)

        ## Build Meta prompt
        top_k_elements = trajectory.get_topk()
        top_k_text = trajectory.get_top_k_str()
        gradient_text = self._format_gradients_for_meta_prompt(gradients)

        # Example instruction placeholders
        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Improved instruction for {task.task_name} based on all the things provided to you in this prompt."'
                for task in tasks
            ]
        )

        meta_prompt = f"""
You are an expert prompt engineer. You are optimizing a task prompt for multiple tasks.

The task LLM receives the following prompt template (the instruction section is what you are optimizing):
---
{current_prompt.to_template_str() if hasattr(current_prompt, "to_template_str") else current_prompt.to_str()}
---

Below is the **Top-{len(top_k_elements)} Trajectory** (past best prompts and their scores):
{top_k_text}

Below are the **Gradients / Improvement suggestions** from the last step:
{gradient_text}

Update only about **{update_percentage}%** of the words from the current instruction for each task.
Your primary goal is to incorporate the improvement suggestions above. You may make the instruction shorter, longer, or restructure it entirely.
Preserve aspects that are working well, but remove or rewrite aspects that are causing errors.

Generate exactly ONE improved candidate prompt **as a single JSON dictionary only**. 
Do not include any text outside the JSON.

The JSON structure should be:
{{
  "instructions": {{
{example_instruction}
  }}
}}
            """.strip()

        return meta_prompt

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        """Parse GPO meta-prompt response.

        Args:
            response: Raw LLM response
            tasks: List of tasks
            **kwargs: Unused

        Returns:
            Dict mapping task names to new instructions

        Raises:
            ValueError: If parsing fails
        """
        json_str = response.strip().replace("{{", "{").replace("}}", "}")
        start = json_str.find("{")
        end = json_str.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(
                f"[GPOOptimizer] No JSON object found in LLM output:\n{response}"
            )

        json_str = (
            json_str[start:end]
            .replace("\n", " ")
            .strip()
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
        )

        try:
            response_json: Dict[str, Any] = json.loads(json_str)
            candidate: Dict[str, str] = response_json["instructions"]
        except Exception as e:
            raise ValueError(
                f"[GPOOptimizer] Failed to parse JSON: {format_exception_msg(e)}. Response:\n{response}\nExtracted string:\n{json_str}"
            )

        if not isinstance(candidate, dict):
            raise ValueError(
                f"[GPOOptimizer] Failed to parse candidate instructions from response: {response}"
            )

        # Return instructions for each task
        return {
            task.task_name: candidate.get(task.task_name, task.task_instruction)
            for task in tasks
        }

    def _format_gradients_for_meta_prompt(
        self, gradients: Dict[Task, List[TextGradient]]
    ) -> str:
        """Format gradients into readable text for meta-prompt.

        Args:
            gradients: Dict mapping tasks to their gradients

        Returns:
            Formatted string of gradients
        """
        formatted: List[str] = []
        for task, grad_list in gradients.items():
            gtext = " ".join(g.gradient_text for g in grad_list)
            formatted.append(f"Task {task.task_name}: {gtext}")
        return "\n".join(formatted)


class TextGradOptimizer(PromptOptimizer):
    """TextGrad-Specific Prompt Optimizer (Yuksekgonul et al., 2024).

    Implements the TGD.step operator from the paper.  The optimizer sees:

    - ``<ROLE>``: the role of the variable being improved
    - ``<VARIABLE>``: the current instruction text for each task
    - ``<CONTEXT>``: a concrete forward-pass example (``<LM_SYSTEM_PROMPT>``,
      ``<LM_INPUT>``, ``<LM_OUTPUT>``) so the optimizer understands how the
      prompt is actually used
    - ``<FEEDBACK>``: the concatenated per-instance textual gradients

    Per-instance gradients are newline-concatenated (the textual analog of
    ``tg.sum``), matching the paper: "gradients propagating from multiple
    instances are concatenated together, thus the optimizer sees all of the
    feedback."
    """

    aliases: ClassVar[List[str]] = ["textgrad"]

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> str:
        predictions = kwargs.get("predictions", [])
        ground_truths = kwargs.get("ground_truths", [])
        input_col_labels: Dict[str, str] = kwargs.get("input_col_labels", {})

        gradient_text = self._format_gradients_for_meta_prompt(gradients)

        current_instructions = current_prompt.instruction
        current_instructions_text = "\n".join(
            [
                f'  "{task.task_name}": "{current_instructions.get(task.task_name, task.task_instruction)}"'
                for task in tasks
            ]
        )

        context_block = self._build_context_block(
            predictions=predictions,
            ground_truths=ground_truths,
            prompt_template=current_prompt,
            input_col_labels=input_col_labels,
        )

        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Improved instruction for {task.task_name} based on the feedback provided."'
                for task in tasks
            ]
        )

        meta_prompt = f"""You are part of an optimization system that improves text. You will receive feedback and use it to improve the variable. Pay attention to the role description and context.

<ROLE>task instructions in the system prompt to a language model</ROLE>

The task LLM receives the following prompt template (the instruction section is what you are optimizing):
---
{current_prompt.to_template_str() if hasattr(current_prompt, "to_template_str") else current_prompt.to_str()}
---

**Current Instructions (the <VARIABLE> to improve):**
<VARIABLE>
{{
{current_instructions_text}
}}
</VARIABLE>

{context_block}

<FEEDBACK>
{gradient_text}
</FEEDBACK>

Improve the instructions using the feedback provided in <FEEDBACK> tags.

Generate exactly ONE improved instruction set **as a single JSON dictionary only**.
Do not include any text outside the JSON.

The JSON structure should be:
{{
  "instructions": {{
{example_instruction}
  }}
}}""".strip()

        return meta_prompt

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        json_str = response.strip().replace("{{", "{").replace("}}", "}")
        start = json_str.find("{")
        end = json_str.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(
                f"[TextGradOptimizer] No JSON object found in LLM output:\n{response}"
            )

        json_str = (
            json_str[start:end]
            .replace("\n", " ")
            .strip()
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
            .removeprefix('"')
            .removesuffix('"')
        )
        try:
            response_json: Dict[str, Any] = json.loads(json_str)
            candidate: Dict[str, str] = response_json["instructions"]
        except Exception as e:
            raise ValueError(
                f"[TextGradOptimizer] Failed to parse JSON: {format_exception_msg(e)}.\nResponse:\n{response}\nExtracted string:\n{json_str}"
            )

        if len(candidate) == 0 or not isinstance(candidate, dict):
            raise ValueError(
                f"[TextGradOptimizer] Failed to parse candidate instructions from response:\n{response}"
            )

        return {
            task.task_name: candidate.get(task.task_name, task.task_instruction)
            for task in tasks
        }

    @staticmethod
    def _format_gradients_for_meta_prompt(
        gradients: Dict[Task, List[TextGradient]],
    ) -> str:
        """Concatenate per-instance gradients with newlines (tg.sum analog)."""
        formatted: List[str] = []
        for task, grad_list in gradients.items():
            task_header = f"Feedback for task '{task.task_name}':"
            per_instance = [f"  - {g.gradient_text}" for g in grad_list]
            formatted.append(task_header + "\n" + "\n".join(per_instance))
        return "\n\n".join(formatted)

    @staticmethod
    def _build_context_block(
        *,
        predictions: list,
        ground_truths: list,
        prompt_template: PromptTemplate,
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build a <CONTEXT> block showing one concrete forward-pass example.

        The paper's TGD optimizer prompt includes the full conversation
        (<LM_SYSTEM_PROMPT>, <LM_INPUT>, <LM_OUTPUT>) so the optimizer can
        see how the prompt was actually used.  We show the first available
        example.
        """
        if len(predictions) == 0 or len(ground_truths) == 0:
            return ""

        pred = predictions[0]
        gt = ground_truths[0]

        lines = ["<CONTEXT>", "", "Here is a representative conversation:", ""]
        lines.append(f"<LM_SYSTEM_PROMPT>\n{prompt_template.to_str()}\n</LM_SYSTEM_PROMPT>")
        lines.append("")

        lines.append("<LM_INPUT>")
        for col, val in gt.inputs.items():
            label = input_col_labels.get(col, col)
            text = str(val)
            if len(text) > 500:
                text = text[:500] + "..."
            lines.append(f"{label}: {text}")
        lines.append("</LM_INPUT>")
        lines.append("")

        lines.append("<LM_OUTPUT>")
        for task_name, val in pred.task_outputs.items():
            lines.append(f"{task_name}: {val}")
        lines.append("</LM_OUTPUT>")
        lines.append("")
        lines.append("</CONTEXT>")

        return "\n".join(lines)


class PE2Optimizer(PromptOptimizer):
    """PE2-specific Prompt Optimizer: continues the multi-turn conversation
    from the PE2GradientComputer's Step 1 reasoning into Step 2 (prompt
    refinement).

    PE2's key architectural property is that the "gradient" (structured
    reasoning) and "update" (new prompt) happen in a single multi-turn
    conversation with the same model.  In PromptMOO's modular pipeline
    we approximate this by concatenating the full Step 1 conversation
    (including the model's own reasoning output) with the Step 2
    instructions into a single prompt.
    """

    aliases: ClassVar[List[str]] = ["pe2"]

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> str:
        pe2_conversation = kwargs.get("_pe2_conversation", {})
        step1_prompt = pe2_conversation.get("step1_prompt", "")
        step1_reasoning = pe2_conversation.get("step1_reasoning", "")

        max_prompt_tokens: int = kwargs.get("max_prompt_tokens", 50)
        step_size: Optional[int] = kwargs.get("step_size")

        current_prompt_text = current_prompt.to_str()

        step_size_line = ""
        if step_size is not None:
            step_size_line = (
                f"* You are allowed to change up to {step_size} words in the original prompt.\n"
            )

        example_instruction = ",\n".join(
            [
                f'        "{t.task_name}": "improved instruction for {t.task_name}"'
                for t in tasks
            ]
        )

        meta_prompt = f"""{step1_prompt}

[Assistant]
{step1_reasoning}

[User]
Now please carefully review your reasoning in Step 1 and help with Step 2: refining the prompt.

## Current Prompt
{current_prompt_text}

## Instructions
{step_size_line}* The total length of each task instruction should be less than {max_prompt_tokens} words.
* Please help edit the per-task instructions so that the updated prompt will not fail on these examples anymore.
* Return ONLY a valid JSON object mapping each task name to its improved instruction.

The JSON structure should be:
{{
  "instructions": {{
{example_instruction}
  }}
}}

Do not include any text outside the JSON."""

        return meta_prompt

    def parse_meta_prompt_response(
        self,
        *,
        response: str,
        tasks: List[Task],
        **kwargs: Dict[str, Any],
    ) -> Dict[str, str]:
        cleaned = response.strip()

        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1

        if start == -1 or end == 0:
            raise ValueError(
                f"[PE2Optimizer] No JSON object found in LLM output:\n{response}"
            )

        json_str = cleaned[start:end].replace("\n", " ").strip()

        try:
            response_json: Dict[str, Any] = json.loads(json_str)
        except json.JSONDecodeError:
            json_str_fallback = (
                json_str
                .replace("{{", "{")
                .replace("}}", "}")
                .removeprefix('"')
                .removesuffix('"')
            )
            try:
                response_json = json.loads(json_str_fallback)
            except Exception as e:
                raise ValueError(
                    f"[PE2Optimizer] Failed to parse JSON: {format_exception_msg(e)}.\n"
                    f"Response:\n{response}\nExtracted string:\n{json_str}"
                )

        if "instructions" in response_json and isinstance(
            response_json["instructions"], dict
        ):
            candidate = response_json["instructions"]
        elif isinstance(response_json, dict):
            candidate = response_json
        else:
            raise ValueError(f"[PE2Optimizer] Invalid response format: {response}")

        return {
            task.task_name: candidate.get(task.task_name, task.task_instruction)
            for task in tasks
        }
