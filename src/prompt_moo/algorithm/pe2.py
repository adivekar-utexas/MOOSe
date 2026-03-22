"""PE2 algorithm, optimizer, gradient computer, and loss computer."""

import json
from typing import Any, ClassVar, Dict, List, Optional, Union

from morphic.typed import format_exception_msg
from pydantic import Field, PrivateAttr

from ..config import promptmoo_config
from ..data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from ..gradient_computer import GradientComputer
from ..llm_utils import apply_prompt_suffix
from ..loss_computer import LossComputer, TaskLevelLossComputer
from ..prompt_algorithm import PromptAlgorithm
from ..prompt_optimizer import PromptOptimizer
from ..prompt_template_utils import PromptTemplate
from ..types import strip_smart_quotes


class PE2(PromptAlgorithm):
    """PE2 algorithm implementation (Ye et al., ICLR 2024).

    PE2 uses a single "proposal model" in a multi-turn conversation to
    both analyze errors (Step 1: structured five-question reasoning) and
    generate an improved prompt (Step 2: refinement).
    """

    aliases = ["pe2"]

    loss_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})
    gradient_computer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})
    prompt_optimizer: Dict[str, Any] = Field(default_factory=lambda: {"name": "pe2"})

    task_losses: Dict[str, str] = Field(default_factory=dict)

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Default loss_batch_size and gradient_batch_size to batch_size."""
        batch_size = data.get("batch_size")
        if batch_size is not None:
            if data.get("loss_batch_size") is None:
                data["loss_batch_size"] = batch_size
            if data.get("gradient_batch_size") is None:
                data["gradient_batch_size"] = batch_size

    pe2_batch_size: int = 2
    max_prompt_tokens: int = 50
    step_size: Optional[int] = None

    _pe2_conversation: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _previous_instructions: Optional[Dict[str, str]] = PrivateAttr(default=None)
    _last_predictions: Optional[list] = PrivateAttr(default=None)
    _last_ground_truths: Optional[list] = PrivateAttr(default=None)

    def _get_algorithm_context(
        self, step: int, batch: Optional[Batch] = None
    ) -> Dict[str, Any]:
        loss_functions = {}
        for task in self.tasks:
            if task.task_name in self.task_losses:
                loss_functions[task.task_name] = self._build_loss_fn_config(
                    task_name=task.task_name,
                    use_textual=False,
                )
            else:
                raise ValueError(f"Unsupported task: {task.task_name}")

        if self._pe2_conversation is None:
            self._pe2_conversation = {}

        context: Dict[str, Any] = {
            "algorithm": "pe2",
            "step": step,
            "loss_functions": loss_functions,
            "input_col_labels": self._require_input_col_labels(),
            "_pe2_conversation": self._pe2_conversation,
            "pe2_batch_size": self.pe2_batch_size,
            "max_prompt_tokens": self.max_prompt_tokens,
        }

        if self.step_size is not None:
            context["step_size"] = self.step_size
        if self._last_predictions is not None:
            context["predictions"] = self._last_predictions
        if self._last_ground_truths is not None:
            context["ground_truths"] = self._last_ground_truths
        if batch is not None:
            context["batch"] = batch

        return context

    # -- Hooks --

    def _after_predict(
        self,
        *,
        step: int,
        predictions: List,
        batch: Batch,
    ) -> None:
        self._last_predictions = predictions
        self._last_ground_truths = batch.samples
        self._pe2_conversation = {}

    def _build_loss_context(self, *, step: int) -> Dict[str, Any]:
        context = self._get_algorithm_context(step)
        context.pop("predictions", None)
        context.pop("ground_truths", None)
        return context

    def _build_gradient_context(self, *, step: int) -> Dict[str, Any]:
        return self._get_algorithm_context(step)

    def _build_optimizer_context(self, *, step: int, batch: Batch) -> Dict[str, Any]:
        return self._get_algorithm_context(step=step, batch=batch)

    def _build_run_config(
        self, *, initial_prompt: PromptTemplate, start_step: int
    ) -> Dict[str, Any]:
        config = super()._build_run_config(
            initial_prompt=initial_prompt,
            start_step=start_step,
        )
        config["pe2_batch_size"] = self.pe2_batch_size
        config["max_prompt_tokens"] = self.max_prompt_tokens
        config["step_size"] = self.step_size
        return config

    def _update_state(
        self,
        step: int,
        feedbacks: Dict,
        gradients: Dict,
        current_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        all_candidates: Optional[List[PromptTemplate]] = None,
        all_candidate_scores: Optional[List[Dict[Task, List[NumericFeedback]]]] = None,
    ) -> None:
        self._previous_instructions = new_prompt.instruction
        self._last_predictions = None
        self._last_ground_truths = None
        self._pe2_conversation = None

    def _serialize_algorithm_context(self, *, step: int) -> Dict[str, Any]:
        return {
            "algorithm": "pe2",
            "step": step,
            "pe2_batch_size": self.pe2_batch_size,
            "max_prompt_tokens": self.max_prompt_tokens,
        }

    def _serialize_algorithm_state(self) -> Dict[str, Any]:
        return {"previous_instructions": self._previous_instructions}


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


class PE2GradientComputer(GradientComputer):
    """PE2 Gradient Computer: builds the multi-turn Step 1 conversation from
    the PE2 meta-prompt and generates structured per-example reasoning.

    PE2 does NOT use separate loss feedback.  Instead, it shows the proposal
    model the raw predictions and ground truths alongside the five structured
    reasoning questions.  The "gradient" is the model's own structured analysis.

    This component also stores the full conversation prefix (system + task
    description + acknowledgment + data turn) so the PE2Optimizer can
    continue the conversation for Step 2.
    """

    aliases = ["pe2"]

    def compute(
        self,
        feedbacks: Dict[Task, List[Union[NumericFeedback, TextualFeedback]]],
        prompt_template: PromptTemplate,
        tasks: List[Task],
        llm_pool: Any,
        gradient_batch_size: int,
        verbosity: int = 1,
        *,
        use_textual_feedback: bool = False,
        predictions: Optional[List[Any]] = None,
        ground_truths: Optional[List[Any]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        gradient_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[TextGradient]]:
        if predictions is None or ground_truths is None:
            raise ValueError(
                "PE2GradientComputer requires 'predictions' and 'ground_truths'"
            )

        full_template: str = kwargs.get(
            "full_template",
            "{{prompt}}\n{{input}}",
        )
        batch_size_shown: int = kwargs.get("pe2_batch_size", 2)

        step1_prompt = self._build_pe2_step1_prompt(
            predictions=predictions,
            ground_truths=ground_truths,
            tasks=tasks,
            prompt_template=prompt_template,
            full_template=full_template,
            batch_size_shown=batch_size_shown,
        )

        prompts = apply_prompt_suffix([step1_prompt], llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts, verbosity=verbosity
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

        reasoning_text = responses[0] if len(responses) > 0 else ""

        pe2_conversation = kwargs.get("_pe2_conversation", {})
        pe2_conversation["step1_prompt"] = step1_prompt
        pe2_conversation["step1_reasoning"] = reasoning_text

        combined_gradient = TextGradient(
            task_name="all_tasks",
            gradient_text=reasoning_text,
            based_on_feedbacks=[],
            gradient_prompt=step1_prompt,
        )

        result: Dict[Task, List[TextGradient]] = {}
        for task in tasks:
            result[task] = [combined_gradient]
        return result

    def _build_pe2_step1_prompt(
        self,
        *,
        predictions: List,
        ground_truths: List,
        tasks: List[Task],
        prompt_template: PromptTemplate,
        full_template: str,
        batch_size_shown: int,
    ) -> str:
        """Build the PE2 Step 1 prompt: the full multi-turn conversation
        serialized as a single string (system + task description +
        acknowledgment + data with five-question template).
        """
        current_prompt_text = prompt_template.to_str()

        examples_text = self._format_examples(
            predictions=predictions,
            ground_truths=ground_truths,
            tasks=tasks,
            max_examples=batch_size_shown,
        )

        num_examples = min(batch_size_shown, len(predictions))

        prompt = f"""[System] You are a helpful assistant.

[User]
A prompt is a text paragraph that outlines the expected actions and instructs the model to generate a specific output. This prompt is concatenated with the input text, and the model then creates the required output.

In our collaboration, we'll work together to refine a prompt. The process consists of two main steps:

## Step 1
I will provide you with the current prompt, how the prompt is concatenated with the input text (i.e., "full template"), along with {num_examples} example(s) that are associated with this prompt. Each example contains the input, the final answer produced by the model, and the ground-truth label to the input. Your task is to analyze the examples, determining whether the existing prompt is describing the task reflected by these examples precisely, and suggest changes to the prompt.

## Step 2
Next, you will carefully review your reasoning in step 1, integrate the insights to craft a new, optimized prompt. Some extra instructions will be provided too.

[Assistant]
Sure, I'd be happy to help you with this prompt engineering problem. Please provide me with the current prompt and the examples you have.

[User]
## Prompt
{current_prompt_text}

## Full Template
This describes how the prompt of interest is concatenated with the input text. The prompt may appear before the input text, or after the input text. Optionally the full template may contain other template information.
```
{full_template}
```

## Examples
{examples_text}

## Instructions
For some of these examples, the output does not match with the label. This may be due to the prompt being misleading or not describing the task precisely.

Please examine the example(s) carefully. Note that the ground-truth labels are __absolutely correct__, but the prompts (task descriptions) may be incorrect and need modification. For each example, provide reasoning according to the following template:

### Example <id>
Input: <input summary>
Output: <model output>
Label: <ground-truth label>
Is the output correct compared to the label: <yes or no, and your reasoning>
Is the output correctly following the given prompt: <yes or no, and your reasoning>
Is the prompt correctly describing the task shown by the input-label pair: <yes or no, and your reasoning>
To output the correct label, is it necessary to edit the prompt: <yes or no, and your reasoning>
If yes, provide detailed analysis and actionable suggestions to edit the prompt: <analysis and suggestions>"""

        return prompt

    def _format_examples(
        self,
        *,
        predictions: List,
        ground_truths: List,
        tasks: List[Task],
        max_examples: int,
    ) -> str:
        """Format prediction/ground-truth pairs for the PE2 examples section.

        Prioritizes failure examples (hard negative sampling) following
        the default PE2 configuration.
        """
        failures = []
        successes = []

        for pred, gt in zip(predictions, ground_truths):
            is_failure = False
            for task in tasks:
                pred_val = pred.task_outputs.get(task.task_name)
                gt_val = gt.ground_truths.get(task.task_name)
                if pred_val is not None and gt_val is not None and pred_val != gt_val:
                    is_failure = True
                    break
            if is_failure:
                failures.append((pred, gt))
            else:
                successes.append((pred, gt))

        selected = failures[:max_examples]
        if len(selected) < max_examples:
            selected.extend(successes[: max_examples - len(selected)])

        lines = []
        for idx, (pred, gt) in enumerate(selected, 1):
            lines.append(f"### Example {idx}")

            input_parts = []
            for col, val in gt.inputs.items():
                text = str(val)
                input_parts.append(f"{col}: {text}")
            lines.append("Input: " + "; ".join(input_parts))

            output_parts = []
            for task in tasks:
                val = pred.task_outputs.get(task.task_name, "N/A")
                output_parts.append(f"{task.task_name}={val}")
            lines.append("Output: " + ", ".join(output_parts))

            label_parts = []
            for task in tasks:
                val = gt.ground_truths.get(task.task_name, "N/A")
                label_parts.append(f"{task.task_name}={val}")
            lines.append("Label: " + ", ".join(label_parts))
            lines.append("")

        return "\n".join(lines)


class PE2LossComputer(LossComputer):
    """PE2-specific Loss Computer: numeric losses only, no textual feedback.

    PE2 does not use a separate loss LLM.  Instead, the proposal model
    sees raw predictions and ground truths directly in the gradient step.
    This loss computer computes numeric metrics (accuracy) purely for
    trajectory tracking and observability; the actual "feedback" consumed
    by PE2's gradient step is the raw prediction data, not these numbers.
    """

    aliases = ["pe2"]

    def compute(
        self,
        predictions: List[PredictionResult],
        ground_truths: List[DatasetSample],
        tasks: List[Task],
        prompt_template: PromptTemplate,
        llm_pool: Optional[Any],
        loss_batch_size: int,
        verbosity: int = 1,
        *,
        loss_functions: Optional[Dict[str, Dict[str, Any]]] = None,
        input_col_labels: Optional[Dict[str, str]] = None,
        loss_task_strategy: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[Task, List[Union[NumericFeedback, TextualFeedback]]]:
        if loss_functions is None:
            raise ValueError(
                f"{self.__class__.__name__}.compute() requires 'loss_functions'"
            )
        result = {}
        task_computer = TaskLevelLossComputer()

        for task in tasks:
            if task.task_name not in loss_functions:
                continue
            loss_fn_config = loss_functions[task.task_name]
            task_batches = task_computer._batch_predictions(
                predictions=predictions,
                ground_truths=ground_truths,
                task=task,
                batch_size=loss_batch_size,
            )
            feedbacks = []
            for pred_batch, gt_batch in task_batches:
                numeric = task_computer._compute_numeric_loss(
                    predictions=pred_batch,
                    ground_truths=gt_batch,
                    task=task,
                    loss_fn_config=loss_fn_config,
                )
                if numeric is not None:
                    feedbacks.append(numeric)
            result[task] = feedbacks
        return result
