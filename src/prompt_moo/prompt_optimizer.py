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
from .data_structures import DatasetSample, OptimizerResult, Task, TextGradient
from .llm_utils import apply_prompt_suffix
from .prompt_template_utils import PromptTemplate
from .types import (
    COMBINE_ALL_TASKS,
    SEPARATE_TASKS,
    extract_instructions_json,
    strip_smart_quotes,
)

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
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Create meta-prompt for prompt optimization.

        Args:
            gradients: Dict of gradients from gradient computer
            current_prompt: Current prompt template
            tasks: List of tasks
            trajectory: Optimization trajectory (PromptTrajectory) for OPRO/GPO
            batch: Current batch info for GPO step-size scheduling
            task_demonstrations: Example (input, ground_truth) pairs for the meta-prompt
            input_col_labels: Mapping from column names to display labels
            predictions: Forward-pass predictions for TextGrad context blocks
            ground_truths: Ground truth samples for TextGrad context blocks
            use_textual_feedback: Whether to include LLM-generated textual gradients (GPO)
            optimizer_task_strategy: "combine_all_tasks" or "separate_tasks" (TextGrad)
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
        *,
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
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
            trajectory: Optimization trajectory (PromptTrajectory) for OPRO/GPO
            batch: Current batch info for GPO step-size scheduling
            task_demonstrations: Example (input, ground_truth) pairs for the meta-prompt
            input_col_labels: Mapping from column names to display labels
            predictions: Forward-pass predictions for TextGrad context blocks
            ground_truths: Ground truth samples for TextGrad context blocks
            use_textual_feedback: Whether to include LLM-generated textual gradients (GPO)
            optimizer_task_strategy: "combine_all_tasks" or "separate_tasks" (TextGrad)
            **kwargs: Algorithm-specific context

        Returns:
            OptimizerResult containing new PromptTemplate, meta_prompt, and raw_response
        """
        # Build meta-prompt
        meta_prompt = self.create_meta_prompt(
            gradients=gradients,
            current_prompt=current_prompt,
            tasks=tasks,
            trajectory=trajectory,
            batch=batch,
            task_demonstrations=task_demonstrations,
            input_col_labels=input_col_labels,
            predictions=predictions,
            ground_truths=ground_truths,
            use_textual_feedback=use_textual_feedback,
            optimizer_task_strategy=optimizer_task_strategy,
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
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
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
        """Parse instructions from LLM response."""
        task_names = [t.task_name for t in tasks]
        return extract_instructions_json(response, task_names=task_names)


class OPROOptimizer(PromptOptimizer):
    """OPRO-specific optimizer (Yang et al., ICLR 2024).

    The meta-prompt follows the paper's three-component structure:
    1. Meta-instructions telling the optimizer what to do
    2. Optimization trajectory: past (instruction, score) pairs, ascending
    3. Task exemplars: (input, ground_truth) pairs showing how the prompt is used
    """

    aliases: ClassVar[List[str]] = ["opro"]

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        if trajectory is None:
            raise ValueError("[OPROOptimizer] Missing required 'trajectory'")

        top_k_str: str = ""
        if len(trajectory) > 0:
            top_k_str = trajectory.get_top_k_str(separator="\n---\n")

        task_names: List[str] = [t.task_name for t in tasks]

        task_demos: List[Any] = (
            task_demonstrations if task_demonstrations is not None else []
        )
        col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else {}
        )

        evaluation_directive = current_prompt.skeleton.split("\n")[0].rstrip(".")
        demos_section = self._format_task_exemplars(
            demonstrations=task_demos,
            tasks=tasks,
            input_col_labels=col_labels,
            evaluation_directive=evaluation_directive,
        )

        if trajectory.order == "worst_to_best":
            order_description = (
                "The instructions are arranged in ascending order based on "
                "their scores, where instructions with higher scores appear last."
            )
        elif trajectory.order == "best_to_worst":
            order_description = (
                "The instructions are arranged in descending order based on "
                "their scores, where instructions with higher scores appear first."
            )
        else:
            order_description = ""

        example_instruction = ",\n".join(
            [
                f'    "{tn}": "improved instruction for {tn}"'
                for tn in task_names
            ]
        )

        meta_prompt = f"""Your task is to generate improved instructions for each task listed below. Below are some previous instruction sets with their scores. {order_description}

{top_k_str}
---
{demos_section}
Generate an instruction for each task that is different from all the instruction sets above and improves the performance scores. The instructions should be concise, effective, and generally applicable to all inputs.

Return ONLY a valid JSON object in this format:
{{
  "instructions": {{
{example_instruction}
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
        task_names = [t.task_name for t in tasks]
        return extract_instructions_json(response, task_names=task_names)

    @staticmethod
    def _format_task_exemplars(
        *,
        demonstrations: List[DatasetSample],
        tasks: List[Task],
        input_col_labels: Dict[str, str],
        evaluation_directive: str,
    ) -> str:
        """Format task exemplars for the OPRO meta-prompt.

        Follows the OPRO paper's exemplar structure (application.tex Fig 2)
        adapted for multi-task: each exemplar shows the input data, the
        evaluation directive with per-task ``<INS_taskname>`` placeholders
        indicating where each instruction will be inserted, and the
        expected output.

        The ``<INS_taskname>`` placeholders serve the same role as the
        paper's ``<INS>`` in ``A: <INS>`` — they tell the optimizer LLM
        exactly where its generated instructions will be placed, without
        showing the full prompt template.
        """
        if len(demonstrations) == 0:
            return ""

        task_names = [t.task_name for t in tasks]
        ins_placeholders = ", ".join(f"<INS_{tn}>" for tn in task_names)

        lines = [
            "",
            f"The following exemplars show how your instructions are applied. "
            f"You replace {ins_placeholders} in the prompt with your "
            f"instructions, then the task LLM reads the input and produces "
            f"an output. The output is correct if it matches the expected output.",
            "",
        ]
        for i, demo in enumerate(demonstrations, 1):
            lines.append(f"Exemplar {i}:")
            lines.append("  Input:")
            for col, val in demo.inputs.items():
                label = input_col_labels.get(col, col)
                lines.append(f"    {label}: {val}")
            lines.append(f"  Instructions: {evaluation_directive}")
            for tn in task_names:
                lines.append(f"    {tn}: <INS_{tn}>")
            gt_parts = []
            for task in tasks:
                gt_val = demo.ground_truths.get(task.task_name)
                if gt_val is not None:
                    gt_parts.append(f"{task.task_name}: {gt_val}")
            lines.append(f"  Expected output: {', '.join(gt_parts)}")
            lines.append("")
        return "\n".join(lines)


class GPOOptimizer(PromptOptimizer):
    """
    GPO-Specific Prompt Optimizer:
    1. Build meta-prompt using trajectory (top-k)
    2. Generate candidate prompts using LLM
    3. Evaluate each candidate
    4. Select best candidate and push to trajectory.
    """

    aliases: ClassVar[List[str]] = ["gpo"]

    def _calculate_step_size(self, step: int, **kwargs: Dict[str, Any]) -> int:
        """Calculate the edit distance constraint (number of words) for this step.

        Implements the GPO paper's cosine-decay schedule:
        - During warmup (step < warmup_steps): linear ramp from 0 to
          initial_step_size.  warmup_steps=0 means no warmup.
        - After warmup: cosine decay from initial_step_size down to
          final_step_size (paper: "reduce to approximately 20% of its
          maximum value").

        Returns an absolute word count (int), not a percentage.
        """
        for required_key in (
            "warmup_steps",
            "total_steps",
            "initial_step_size",
            "final_step_size",
        ):
            if required_key not in kwargs:
                raise ValueError(
                    f"GPOOptimizer._calculate_step_size requires '{required_key}' in kwargs"
                )
        warmup_steps: int = kwargs["warmup_steps"]
        total_steps: int = kwargs["total_steps"]
        initial_step_size: int = kwargs["initial_step_size"]
        final_step_size: int = kwargs["final_step_size"]

        if warmup_steps > 0 and step < warmup_steps:
            progress = (step + 1) / warmup_steps
            current_step_size = initial_step_size * progress
        else:
            decay_start = warmup_steps
            decay_length = max(1, total_steps - warmup_steps)
            progress = min(1.0, (step - decay_start) / decay_length)
            cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
            current_step_size = (
                final_step_size + (initial_step_size - final_step_size) * cosine_decay
            )

        return max(1, round(current_step_size))

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Build GPO meta-prompt with trajectory and step-size scheduling.

        Paper-faithful mode (use_textual_feedback=False): the meta-prompt
        contains only trajectory (prompt, score) pairs + current prompt
        template + edit distance constraint.  No "gradient" section.

        Hybrid mode (use_textual_feedback=True): additionally includes
        LLM-generated improvement suggestions.
        """
        if batch is None:
            raise ValueError("[GPOOptimizer] Missing required 'batch'")

        if trajectory is None:
            raise ValueError("[GPOOptimizer] Missing required 'trajectory'")
        step: int = batch.step

        max_word_changes = self._calculate_step_size(step=step, **kwargs)

        top_k_retrieve: Optional[int] = kwargs.get("top_k_retrieve")
        trajectory_strategy: str = kwargs.get("trajectory_strategy", "importance")

        if trajectory_strategy == "relevance":
            embed_fn = kwargs.get("embed_fn")
            if embed_fn is None:
                raise ValueError(
                    "[GPOOptimizer] trajectory_strategy='relevance' requires "
                    "'embed_fn' in kwargs (set by GPO._get_algorithm_context)."
                )
            query_embedding = embed_fn(instructions=current_prompt.instruction)
            top_k_elements = trajectory.get_most_similar(
                query_embedding=query_embedding,
                limit=top_k_retrieve or 7,
            )
        else:
            top_k_elements = trajectory.get_topk(limit=top_k_retrieve)

        top_k_text = "\n".join([str(e) for e in top_k_elements])

        has_llm_gradients = use_textual_feedback and any(
            g.gradient_prompt is not None
            for grad_list in gradients.values()
            for g in grad_list
        )

        gradient_section = ""
        if has_llm_gradients:
            gradient_text = self._format_gradients_for_meta_prompt(gradients)
            gradient_section = f"""
Below are the **Gradients / Improvement suggestions** from the last step:
{gradient_text}

Your primary goal is to incorporate the improvement suggestions above. You may make the instruction shorter, longer, or restructure it entirely.
Preserve aspects that are working well, but remove or rewrite aspects that are causing errors.
"""

        task_demos: List[Any] = (
            task_demonstrations if task_demonstrations is not None else []
        )
        col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else {}
        )
        demos_section = self._format_task_demonstrations(
            demonstrations=task_demos,
            tasks=tasks,
            input_col_labels=col_labels,
        )

        example_instruction = ",\n".join(
            [
                f'        "{task.task_name}": "Improved instruction for {task.task_name} based on all the things provided to you in this prompt."'
                for task in tasks
            ]
        )

        meta_prompt = f"""Your task is to write improved instructions to replace the current Instructions in the prompt template below.

The task LLM receives the following prompt template (the Instructions section is what you are optimizing):
---
{current_prompt.to_template_str() if hasattr(current_prompt, "to_template_str") else current_prompt.to_str()}
---

Below are the previous instructions with their scores. The score ranges from 0 to 100, and higher scores indicate better quality.
{top_k_text}
{demos_section}{gradient_section}
Carefully analyze the previous instructions and their scores, and write new improved instructions.
You are allowed to change up to {max_word_changes} words in the current instructions for each task.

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
        task_names = [t.task_name for t in tasks]
        result = extract_instructions_json(response, task_names=task_names)
        for task in tasks:
            if task.task_name not in result:
                result[task.task_name] = task.task_instruction
        return result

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

    @staticmethod
    def _format_task_demonstrations(
        *,
        demonstrations: List[DatasetSample],
        tasks: List[Task],
        input_col_labels: Dict[str, str],
    ) -> str:
        """Format task demonstrations for the meta-prompt.

        Follows the GPO paper's format: shows (input, expected output) pairs so
        the optimizer LLM understands how the prompt is applied to real data.
        Returns an empty string when no demonstrations are available.
        """
        if len(demonstrations) == 0:
            return ""

        lines = [
            "The following exemplars show how the prompt is applied to real data. "
            "The input is what the task LLM receives (after the prompt), and the "
            "output is the expected correct answer.",
            "",
        ]
        for i, demo in enumerate(demonstrations, 1):
            lines.append(f"Example {i}:")
            lines.append("  Input:")
            for col, val in demo.inputs.items():
                label = input_col_labels.get(col, col)
                lines.append(f"    {label}: {val}")
            lines.append("  Expected output:")
            gt_parts = []
            for task in tasks:
                gt_val = demo.ground_truths.get(task.task_name)
                if gt_val is not None:
                    gt_parts.append(f"{task.task_name}: {gt_val}")
            lines.append(f"    {', '.join(gt_parts)}")
            lines.append("")

        return "\n".join(lines) + "\n"


class TextGradOptimizer(PromptOptimizer):
    """TextGrad-Specific Prompt Optimizer (Yuksekgonul et al., 2024).

    Implements the TGD.step operator from the paper.  The optimizer sees:

    - ``<ROLE>``: the role of the variable being improved
    - ``<VARIABLE>``: the current instruction text for each task
    - ``<CONTEXT>``: concrete forward-pass examples (``<LM_SYSTEM_PROMPT>``,
      ``<LM_INPUT>``, ``<LM_OUTPUT>``) so the optimizer understands how the
      prompt is actually used
    - ``<FEEDBACK>``: the concatenated per-instance textual gradients

    Per-instance gradients are newline-concatenated (the textual analog of
    ``tg.sum``), matching the paper: "gradients propagating from multiple
    instances are concatenated together, thus the optimizer sees all of the
    feedback."

    Multi-task strategy (``optimizer_task_strategy``):
        ``"combine_all_tasks"`` (default): 1 optimizer call producing a dict
            of all task instructions simultaneously.
        ``"separate_tasks"``: K independent optimizer calls, each updating
            one task's instruction.  Each call sees only that task's
            gradients and produces a single instruction string.
    """

    aliases: ClassVar[List[str]] = ["textgrad"]

    def optimize(
        self,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        verbosity: int = 1,
        *,
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> OptimizerResult:
        """Override to support separate_tasks mode with K independent calls."""
        strategy: str = (
            optimizer_task_strategy
            if optimizer_task_strategy is not None
            else COMBINE_ALL_TASKS
        )
        if strategy not in (SEPARATE_TASKS, COMBINE_ALL_TASKS):
            raise ValueError(
                f"TextGradOptimizer: unknown optimizer_task_strategy={strategy!r}. "
                f"Must be {SEPARATE_TASKS!r} or {COMBINE_ALL_TASKS!r}."
            )

        if strategy == SEPARATE_TASKS:
            return self._optimize_separate(
                gradients=gradients,
                current_prompt=current_prompt,
                tasks=tasks,
                llm_pool=llm_pool,
                verbosity=verbosity,
                predictions=predictions,
                ground_truths=ground_truths,
                input_col_labels=input_col_labels,
                **kwargs,
            )
        return super().optimize(
            gradients=gradients,
            current_prompt=current_prompt,
            tasks=tasks,
            llm_pool=llm_pool,
            verbosity=verbosity,
            trajectory=trajectory,
            batch=batch,
            task_demonstrations=task_demonstrations,
            input_col_labels=input_col_labels,
            predictions=predictions,
            ground_truths=ground_truths,
            use_textual_feedback=use_textual_feedback,
            optimizer_task_strategy=optimizer_task_strategy,
            **kwargs,
        )

    def _optimize_separate(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        verbosity: int,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> OptimizerResult:
        """Separate-tasks mode: K independent optimizer calls.

        Each call receives only one task's gradients and the <CONTEXT> with
        that task's forward-pass data.  Produces one instruction per call.
        Results are merged into a single OptimizerResult with all tasks.
        """
        if predictions is None:
            raise ValueError(
                "TextGradOptimizer separate_tasks mode requires 'predictions' "
                "to build per-task <CONTEXT> blocks."
            )
        if ground_truths is None:
            raise ValueError(
                "TextGradOptimizer separate_tasks mode requires 'ground_truths' "
                "to build per-task <CONTEXT> blocks."
            )
        col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else {}
        )

        all_meta_prompts: List[str] = []
        all_new_instructions: Dict[str, str] = {}

        for task in tasks:
            task_gradients = gradients.get(task, [])
            meta_prompt = self._create_single_task_meta_prompt(
                gradients=task_gradients,
                task=task,
                current_prompt=current_prompt,
                predictions=predictions,
                ground_truths=ground_truths,
                input_col_labels=col_labels,
            )
            all_meta_prompts.append(meta_prompt)

        from .llm_utils import apply_prompt_suffix

        cfg = promptmoo_config.defaults
        prompts_to_send = apply_prompt_suffix(all_meta_prompts, llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts_to_send,
            verbosity=verbosity,
        ).result(timeout=cfg.batch_invocation_timeout)

        if len(responses) != len(tasks):
            raise ValueError(
                f"TextGradOptimizer separate_tasks: expected {len(tasks)} responses, "
                f"got {len(responses)}"
            )

        for task, response in zip(tasks, responses):
            instruction = str(response).strip()
            instruction = strip_smart_quotes(instruction)
            if len(instruction) == 0:
                instruction = task.task_instruction
            all_new_instructions[task.task_name] = instruction

        updated_tasks = []
        for task in tasks:
            updated_tasks.append(
                Task(
                    task_name=task.task_name,
                    task_description=task.task_description,
                    task_instruction=all_new_instructions[task.task_name],
                    gt_col=task.gt_col,
                )
            )

        new_prompt = PromptTemplate.of(
            "multi",
            skeleton=current_prompt.skeleton,
            instruction=all_new_instructions,
            tasks=updated_tasks,
        )

        combined_meta = "\n\n---\n\n".join(all_meta_prompts)
        return OptimizerResult(
            new_prompt=new_prompt,
            meta_prompt=combined_meta,
            raw_response=str(all_new_instructions),
        )

    def _create_single_task_meta_prompt(
        self,
        *,
        gradients: List[TextGradient],
        task: Task,
        current_prompt: PromptTemplate,
        predictions: List[Any],
        ground_truths: List[Any],
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build an optimizer prompt for a single task (separate_tasks mode).

        The prompt targets one task's instruction as the <VARIABLE>, includes
        only that task's gradients in <FEEDBACK>, and shows the full context.
        """
        current_instructions = current_prompt.instruction
        current_instr = current_instructions.get(task.task_name, task.task_instruction)

        gradient_text = "\n".join(f"  - {g.gradient_text}" for g in gradients)

        context_block = self._build_context_block(
            predictions=predictions,
            ground_truths=ground_truths,
            prompt_template=current_prompt,
            input_col_labels=input_col_labels,
        )

        return f"""You are part of an optimization system that improves text. You will receive feedback and use it to improve the variable. Pay attention to the role description and context.

<ROLE>instruction for the '{task.task_name}' task in the system prompt to a language model</ROLE>

The task LLM receives the following prompt template (the instruction section is what you are optimizing):
---
{current_prompt.to_template_str() if hasattr(current_prompt, "to_template_str") else current_prompt.to_str()}
---

**Current Instruction (the <VARIABLE> to improve):**
<VARIABLE>{current_instr}</VARIABLE>

{context_block}

<FEEDBACK>
{gradient_text}
</FEEDBACK>

Improve the instruction using the feedback provided in <FEEDBACK> tags.
Output ONLY the improved instruction text for '{task.task_name}'. Do not include JSON, quotes, or any other formatting.
""".strip()

    def create_meta_prompt(
        self,
        *,
        gradients: Dict[Task, List[TextGradient]],
        current_prompt: PromptTemplate,
        tasks: List[Task],
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        """Build the combine_all_tasks meta-prompt (default mode)."""
        preds: List[Any] = predictions if predictions is not None else []
        gts: List[Any] = ground_truths if ground_truths is not None else []
        col_labels: Dict[str, str] = (
            input_col_labels if input_col_labels is not None else {}
        )

        gradient_text = self._format_gradients_for_meta_prompt(gradients)

        current_instructions = current_prompt.instruction
        current_instructions_text = "\n".join(
            [
                f'  "{task.task_name}": "{current_instructions.get(task.task_name, task.task_instruction)}"'
                for task in tasks
            ]
        )

        context_block = self._build_context_block(
            predictions=preds,
            ground_truths=gts,
            prompt_template=current_prompt,
            input_col_labels=col_labels,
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
        task_names = [t.task_name for t in tasks]
        result = extract_instructions_json(response, task_names=task_names)
        for task in tasks:
            if task.task_name not in result:
                result[task.task_name] = task.task_instruction
        return result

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
        predictions: List[Any],
        ground_truths: List[Any],
        prompt_template: PromptTemplate,
        input_col_labels: Dict[str, str],
    ) -> str:
        """Build a <CONTEXT> block showing all forward-pass conversations.

        The paper's TGD optimizer prompt includes the full conversation
        (<LM_SYSTEM_PROMPT>, <LM_INPUT>, <LM_OUTPUT>) so the optimizer can
        see how the prompt was actually used.  We show the system prompt
        once, then every (input, output) pair so the optimizer can ground
        each piece of per-instance feedback in the corresponding data.
        """
        if len(predictions) == 0 or len(ground_truths) == 0:
            return ""

        lines = ["<CONTEXT>", ""]

        lines.append(
            f"<LM_SYSTEM_PROMPT>\n{prompt_template.to_str()}\n</LM_SYSTEM_PROMPT>"
        )
        lines.append("")

        num_examples = min(len(predictions), len(ground_truths))
        for idx in range(num_examples):
            pred = predictions[idx]
            gt = ground_truths[idx]

            if num_examples > 1:
                lines.append(f"--- Conversation {idx + 1}/{num_examples} ---")
                lines.append("")

            lines.append("<LM_INPUT>")
            for col, val in gt.inputs.items():
                label = input_col_labels.get(col, col)
                text = str(val)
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
        trajectory: Optional[Any] = None,
        batch: Optional[Any] = None,
        task_demonstrations: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        use_textual_feedback: bool = False,
        optimizer_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> str:
        pe2_conversation = kwargs.get("_pe2_conversation", {})
        step1_prompt = pe2_conversation.get("step1_prompt", "")
        step1_reasoning = pe2_conversation.get("step1_reasoning", "")

        max_prompt_tokens: int = kwargs.get("max_prompt_tokens", 50)
        step_size: Optional[int] = kwargs.get("step_size")

        current_prompt_text = current_prompt.to_str()

        step_size_line = ""
        if step_size is not None:
            step_size_line = f"* You are allowed to change up to {step_size} words in the original prompt.\n"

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
            json_str_fallback = strip_smart_quotes(
                json_str.replace("{{", "{").replace("}}", "}")
            )
            try:
                response_json = json.loads(json_str_fallback)
            except (json.JSONDecodeError, KeyError, ValueError) as e:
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
