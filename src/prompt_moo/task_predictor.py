"""
Task Predictor: Transforms dataset samples into predictions using LLM.

This is Step 1 of the optimization pipeline.
"""

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Union

from litellm.types.decisions import (
    MAX_DECISION_QUESTIONS,
    ChoiceAnswer,
    DecisionsResponse,
    ScoreAnswer,
)
from morphic import Registry, Typed, validate
from morphic.typed import format_exception_msg
from pydantic import SkipValidation
from slowburn import SystemOneRequest

from .config import promptmoo_config
from .data_structures import Batch, DatasetSample, PredictionResult
from .llm_utils import apply_prompt_suffix
from .prompt_template import PromptTemplate
from .runtime_config import is_decision_model
from .task_output_spec import (
    BinaryOutputSpec,
    CategoricalOutputSpec,
    FloatRangeOutputSpec,
    OrdinalIntOutputSpec,
    OrdinalStrOutputSpec,
    TaskOutputSpec,
)
from .types import DecisionLLMPool, strip_smart_quotes

# Export validator for use when creating LLM pools
__all__ = [
    "TaskPredictor",
    "StandardTaskPredictor",
    "DecisionTaskPredictor",
    "resolve_task_predictor_name",
    "check_task_predictor_matches_model",
    "is_decision_model_pool",
    "validate_task_response",
]


@validate
def parse_task_response(response: str, **context) -> dict:
    """Parse JSON from LLM response.

    Handles clean JSON, preamble/postamble text, code fences, and
    escaped ``{{``/``}}`` braces from f-string template echo.

    Args:
        response: Raw LLM response text

    Returns:
        Parsed JSON dict

    Raises:
        ValueError: If no valid JSON found or parsing fails
    """
    if response is None:
        raise ValueError("Response from LLM was None.")

    if isinstance(response, Exception):
        raise ValueError(
            f"LLM call resulted in an exception: {format_exception_msg(response)}"
        )

    if not isinstance(response, str):
        response = str(response)

    text: str = response.strip()

    fence_match: Optional[re.Match] = re.search(
        r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL
    )
    if fence_match is not None:
        inner: str = fence_match.group(1).strip()
        if len(inner) > 0 and "{" in inner:
            text = inner

    start: int = text.find("{")
    end: int = text.rfind("}") + 1

    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in response:\n{response}")

    json_str: str = strip_smart_quotes(text[start:end])

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass

    # Fallback: try replacing escaped braces from template echo
    fallback: str = json_str.replace("{{", "{").replace("}}", "}")
    try:
        return json.loads(fallback)
    except (json.JSONDecodeError, ValueError) as e:
        raise ValueError(
            f"Failed to parse JSON: {format_exception_msg(e)}.\nResponse:\n{response}"
        )


def validate_task_response(result: str, **context) -> bool:
    """Validator for task predictor responses - ensures valid JSON.

    Args:
        result: Raw LLM response text
        **context: Additional context (unused)

    Returns:
        True if response contains valid JSON, False otherwise
    """
    if result is None or not isinstance(result, str):
        return False

    try:
        parse_task_response(result)
        return True
    except (ValueError, json.JSONDecodeError):
        return False


def _extract_numeric_outputs(parsed: dict, task_output_mappings: Optional[Dict[str, dict]] = None) -> dict:
    """Extract numeric task scores from a parsed JSON dict.

    Handles:
    - int/float values (normal case): kept as-is
    - String integers ("5"): coerced to int
    - String floats ("4.5"): coerced to float
    - String labels with a provided mapping: mapped to integer codes
    - Booleans: excluded (bool is subclass of int in Python)
    """
    result: Dict[str, Union[int, float]] = {}
    mappings: Dict[str, dict] = task_output_mappings or {}
    for k, v in parsed.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            result[k] = v
            continue
        if isinstance(v, str):
            v_stripped: str = v.strip()
            if v_stripped == "":
                continue
            try:
                result[k] = int(v_stripped)
                continue
            except ValueError:
                pass
            try:
                result[k] = float(v_stripped)
                continue
            except ValueError:
                pass
            mapping = mappings.get(k)
            if isinstance(mapping, dict):
                normalized = mapping.get(v_stripped.lower())
                if normalized is not None:
                    result[k] = normalized
                    continue
    return result


class TaskPredictor(Typed, Registry, ABC):
    """Transforms dataset samples into predictions.

    This is a transformer component that takes a batch of samples and produces predictions.
    """

    _allow_subclass_override = True

    @abstractmethod
    def predict(
        self,
        batch: Batch,
        prompt_template: PromptTemplate,
        llm_pool: Any,  # LLMPool protocol; see types.py
        verbosity: int = 1,
        **kwargs,
    ) -> List[PredictionResult]:
        """Generate predictions for batch.

        Args:
            batch: Batch of dataset samples to predict on
            prompt_template: Current prompt template to use
            llm_pool: LLM worker pool for making predictions
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)
            **kwargs: Algorithm-specific context (e.g., trajectory)

        Returns:
            List of PredictionResult objects, one per sample
        """
        pass


class StandardTaskPredictor(TaskPredictor):
    """Standard implementation: format prompts and call LLM in parallel."""

    aliases = ["standard", "default"]

    @validate
    def predict(
        self,
        batch: Batch,
        prompt_template: PromptTemplate,
        llm_pool: Any,  # LLMPool protocol; see types.py
        verbosity: int = 1,
        failure_tolerance: float = 0.05,
        **kwargs,
    ) -> List[PredictionResult]:
        """Generate predictions for batch using standard prompt formatting.

        Args:
            batch: Batch of dataset samples
            prompt_template: Current prompt template (carries ``input_col_labels``
                for sample rendering)
            llm_pool: LLM worker pool
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)

        Returns:
            List of PredictionResult objects
        """
        prompts: List[str] = []
        for sample in batch.samples:
            prompts.append(prompt_template.render_task_prompt(sample=sample))

        prompts = apply_prompt_suffix(prompts, llm_pool)
        responses = llm_pool.call_llm_batch(
            prompts=prompts,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)

        # Parse responses into PredictionResult
        results: List[PredictionResult] = []
        num_failed_parsing: int = 0
        for sample, prompt, response in zip(batch.samples, prompts, responses):
            try:
                outputs: dict = parse_task_response(response)
            except ValueError as e:
                num_failed_parsing += 1
                error_message: str = format_exception_msg(e)
                if verbosity >= 1:
                    print(
                        f"Failed to parse task response for sample {sample.sample_id}:\n{error_message}"
                    )
                results.append(
                    PredictionResult(
                        sample_id=sample.sample_id,
                        prompt=prompt,
                        task_outputs={},
                        raw_response=response
                        if isinstance(response, str)
                        else str(response),
                        parser_error=error_message,
                    )
                )
                continue
            results.append(
                PredictionResult(
                    sample_id=sample.sample_id,
                    prompt=prompt,
                    task_outputs=_extract_numeric_outputs(
                        outputs,
                        task_output_mappings=getattr(prompt_template, "task_output_mappings", None),
                    ),
                    raw_response=response,
                )
            )
        if num_failed_parsing >= len(batch.samples) * failure_tolerance:
            raise ValueError(
                f"Too many task responses failed to parse: {num_failed_parsing} out of {len(batch.samples)}"
            )
        return results


# System One accepts at most 10 levels per score question (litellm ScoreQuestion).
_MAX_SCORE_LEVELS: int = 10


class _DecisionQuestionPlan(Typed):
    """How one task is asked as a System One question and how its answer is decoded.

    ``answer_values[i]`` is the task output for the i-th choice label (choice
    questions) or the i-th score level (score questions).
    """

    task_name: str
    question: Dict[str, Any]
    answer_values: Dict[str, Union[int, str]]


class DecisionTaskPredictor(TaskPredictor):
    """Predicts with a decision model (e.g. ``typesafe/jev-latest``) via System One.

    One request per sample, with one question per task. The question type is
    derived from the task's output spec and label mapping; the instructions are
    the prompt's ``prefix`` and ``evaluation_directive`` plus the per-task
    ``instruction`` (the text the optimizer edits). The prompt's ``skeleton``
    and JSON output format are excluded because the typed question replaces them.

    Predictions are discrete: score answers use the most probable level, not
    the expected score. The full answer (with probabilities) is kept in
    ``PredictionResult.raw_response``.
    """

    aliases = ["decision", "systemone"]

    @validate
    def predict(
        self,
        batch: Batch,
        prompt_template: PromptTemplate,
        llm_pool: SkipValidation[DecisionLLMPool],
        verbosity: int = 1,
        failure_tolerance: float = 0.05,
        *,
        task_output_specs: Dict[str, TaskOutputSpec],
        input_col_labels: Dict[str, str],
        **kwargs,
    ) -> List[PredictionResult]:
        """Generate predictions for a batch with one System One request per sample.

        Args:
            batch: Batch of dataset samples.
            prompt_template: Current prompt template.
            llm_pool: Decision-model pool (``call_systemone_batch``).
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug.
            failure_tolerance: Raise when at least this fraction of samples
                has a refused, missing or undecodable answer.
            task_output_specs: Output spec per task; decides each question type.
            input_col_labels: Display label per input column, used as the
                ``state`` keys.
            **kwargs: Algorithm-specific context (unused).

        Returns:
            One PredictionResult per sample, in batch order.

        Raises:
            ValueError: Before any API call, when a task has no spec, a spec
                cannot be asked as a System One question, an input column has
                no label, or the prompt has more than 128 tasks.
        """
        plans: List[_DecisionQuestionPlan] = self._plan_questions(
            prompt_template=prompt_template,
            task_output_specs=task_output_specs,
        )
        requests: List[SystemOneRequest] = [
            SystemOneRequest(
                state=self._sample_state(sample=sample, input_col_labels=input_col_labels),
                questions={plan.task_name: plan.question for plan in plans},
            )
            for sample in batch.samples
        ]
        responses: List[DecisionsResponse] = llm_pool.call_systemone_batch(
            requests=requests,
            verbosity=verbosity,
        ).result(timeout=promptmoo_config.defaults.batch_invocation_timeout)
        if len(responses) != len(requests):
            raise ValueError(
                f"Decision pool returned {len(responses)} responses for {len(requests)} requests."
            )

        results: List[PredictionResult] = []
        num_failed: int = 0
        for sample, request, response in zip(batch.samples, requests, responses):
            sample: DatasetSample
            request: SystemOneRequest
            response: DecisionsResponse
            task_outputs: Dict[str, Union[int, str]] = {}
            errors: List[str] = []
            for plan in plans:
                try:
                    task_outputs[plan.task_name] = self._decode_answer(plan=plan, response=response)
                except ValueError as decode_error:
                    errors.append(format_exception_msg(decode_error))
            parser_error: Optional[str] = "; ".join(errors) if len(errors) > 0 else None
            if parser_error is not None:
                num_failed += 1
                if verbosity >= 1:
                    print(f"Failed to decode decision answers for sample {sample.sample_id}:\n{parser_error}")
            results.append(
                PredictionResult(
                    sample_id=sample.sample_id,
                    prompt=json.dumps(
                        {"state": request.state, "questions": request.questions},
                        sort_keys=True, ensure_ascii=False, default=str,
                    ),
                    task_outputs=task_outputs,
                    raw_response=json.dumps(
                        response.model_dump(mode="json", include={"model", "answers", "usage"}),
                        sort_keys=True, ensure_ascii=False,
                    ),
                    parser_error=parser_error,
                )
            )
        if num_failed >= len(batch.samples) * failure_tolerance:
            raise ValueError(
                f"Too many decision answers were refused or undecodable: "
                f"{num_failed} out of {len(batch.samples)}"
            )
        return results

    @staticmethod
    def _sample_state(*, sample: DatasetSample, input_col_labels: Dict[str, str]) -> Dict[str, object]:
        state: Dict[str, object] = {}
        for column, value in sample.inputs.items():
            if column not in input_col_labels:
                raise ValueError(
                    f"Input column {column!r} of sample {sample.sample_id!r} has no label in "
                    f"input_col_labels. Available labels: {input_col_labels}."
                )
            state[input_col_labels[column]] = value
        return state

    @classmethod
    def _plan_questions(
        cls,
        *,
        prompt_template: PromptTemplate,
        task_output_specs: Dict[str, TaskOutputSpec],
    ) -> List[_DecisionQuestionPlan]:
        if len(prompt_template.tasks) > MAX_DECISION_QUESTIONS:
            raise ValueError(
                f"System One accepts at most {MAX_DECISION_QUESTIONS} questions per request; "
                f"the prompt has {len(prompt_template.tasks)} tasks."
            )
        preamble: List[str] = [
            text.strip()
            for text in (prompt_template.prefix, prompt_template.evaluation_directive)
            if len(text.strip()) > 0
        ]
        plans: List[_DecisionQuestionPlan] = []
        for task in prompt_template.tasks:
            if task.task_name not in task_output_specs:
                raise ValueError(
                    f"Task {task.task_name!r} has no output spec; DecisionTaskPredictor needs one per task. "
                    f"Available specs: {list(task_output_specs.keys())}."
                )
            instructions: str = "\n\n".join([*preamble, prompt_template.instruction[task.task_name]])
            mapping: Optional[Dict[str, int]] = prompt_template.task_output_mappings.get(task.task_name)
            plans.append(
                cls._plan_question(
                    task_name=task.task_name,
                    spec=task_output_specs[task.task_name],
                    mapping=mapping if mapping is not None and len(mapping) > 0 else None,
                    instructions=instructions,
                )
            )
        return plans

    @classmethod
    def _plan_question(
        cls,
        *,
        task_name: str,
        spec: TaskOutputSpec,
        mapping: Optional[Dict[str, int]],
        instructions: str,
    ) -> _DecisionQuestionPlan:
        if mapping is not None:
            # Label mappings (e.g. WildGuard harmful:0 / unharmful:1) keep label
            # semantics explicit as a choice; the answer maps back to its code.
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {label: cls._mapped_label_criterion(spec=spec, code=code)
                                 for label, code in mapping.items()},
                },
                answer_values=dict(mapping),
            )
        if isinstance(spec, OrdinalIntOutputSpec):
            levels: List[int] = list(range(spec.min_val, spec.max_val + 1))
            cls._check_score_levels(task_name=task_name, spec=spec, num_levels=len(levels))
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "score",
                    "instructions": instructions,
                    "criteria": list(spec.criteria) if spec.criteria is not None else [str(v) for v in levels],
                },
                answer_values={str(index): value for index, value in enumerate(levels)},
            )
        elif isinstance(spec, OrdinalStrOutputSpec):
            cls._check_score_levels(task_name=task_name, spec=spec, num_levels=len(spec.ordered_labels))
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "score",
                    "instructions": instructions,
                    "criteria": list(spec.criteria) if spec.criteria is not None else list(spec.ordered_labels),
                },
                answer_values={str(index): label for index, label in enumerate(spec.ordered_labels)},
            )
        elif isinstance(spec, CategoricalOutputSpec):
            descriptions: Dict[str, str] = spec.criteria if spec.criteria is not None else {}
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {label: descriptions.get(label) for label in spec.labels},
                },
                answer_values={label: label for label in spec.labels},
            )
        elif isinstance(spec, BinaryOutputSpec):
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": {spec.true_label: None, spec.false_label: None},
                },
                answer_values={spec.true_label: spec.true_label, spec.false_label: spec.false_label},
            )
        elif isinstance(spec, FloatRangeOutputSpec):
            raise ValueError(
                f"Task {task_name!r} has a {type(spec).__name__} ({spec.min_val} to {spec.max_val}); "
                f"decision models only answer discrete questions. Use an ordinal or categorical spec."
            )
        else:
            raise ValueError(
                f"Task {task_name!r} has unsupported output spec {type(spec).__name__} for "
                f"DecisionTaskPredictor. Supported: OrdinalIntOutputSpec, OrdinalStrOutputSpec, "
                f"CategoricalOutputSpec, BinaryOutputSpec."
            )

    @staticmethod
    def _mapped_label_criterion(*, spec: TaskOutputSpec, code: int) -> Optional[str]:
        """Describe a mapped label with the ordinal rubric text of its code, when one exists."""
        if isinstance(spec, OrdinalIntOutputSpec) and spec.criteria is not None:
            index: int = code - spec.min_val
            if 0 <= index < len(spec.criteria):
                return spec.criteria[index]
        return None

    @staticmethod
    def _check_score_levels(*, task_name: str, spec: TaskOutputSpec, num_levels: int) -> None:
        if num_levels > _MAX_SCORE_LEVELS:
            raise ValueError(
                f"Task {task_name!r} has a {type(spec).__name__} with {num_levels} levels; "
                f"System One score questions allow at most {_MAX_SCORE_LEVELS}. "
                f"Use fewer levels or add a label mapping (asked as a choice question)."
            )

    @staticmethod
    def _decode_answer(*, plan: _DecisionQuestionPlan, response: DecisionsResponse) -> Union[int, str]:
        if plan.task_name not in response.answers:
            raise ValueError(
                f"Task {plan.task_name!r}: no answer (refused or missing). "
                f"Answered tasks: {list(response.answers.keys())}."
            )
        answer: object = response.answers[plan.task_name]
        question_type: object = plan.question["type"]
        if question_type == "choice":
            if not isinstance(answer, ChoiceAnswer):
                raise ValueError(f"Task {plan.task_name!r}: expected a choice answer, received {answer!r}.")
            key: str = answer.choice
        elif question_type == "score":
            if not isinstance(answer, ScoreAnswer):
                raise ValueError(f"Task {plan.task_name!r}: expected a score answer, received {answer!r}.")
            if len(answer.probabilities) == 0:
                raise ValueError(f"Task {plan.task_name!r}: score answer has no level probabilities.")
            key = max(answer.probabilities.items(), key=lambda item: item[1])[0]
        else:
            raise ValueError(f"Task {plan.task_name!r}: unknown planned question type {question_type!r}.")
        if key not in plan.answer_values:
            raise ValueError(
                f"Task {plan.task_name!r}: answer {key!r} is not one of the asked options "
                f"{list(plan.answer_values.keys())}."
            )
        return plan.answer_values[key]


@validate
def is_decision_model_pool(llm_pool: Any) -> bool:
    """Whether a PromptMOO-built pool (stamped with ``_promptmoo_model_config``) serves a decision model.

    Unstamped, caller-owned pools (test doubles) and ``None`` are not decision
    pools: there is no model name to check.
    """
    if llm_pool is None or "_promptmoo_model_config" not in vars(llm_pool):
        return False
    return is_decision_model(model_name=vars(llm_pool)["_promptmoo_model_config"]["name"])


@validate
def resolve_task_predictor_name(*, task_llm: Any) -> str:
    """The task predictor a task pool needs: ``"decision"`` for decision models, else ``"standard"``.

    The model name comes from the ``_promptmoo_model_config`` stamp set by
    ``LLMConfig.build`` and ``algo_builder.create_role_llm``. A pool without the
    stamp (a caller-owned pool such as a test double), or no pool, resolves to
    ``"standard"``: auto-selection applies only to PromptMOO-built pools.

    Args:
        task_llm: The task-role pool (``LLMPool`` or ``DecisionLLMPool``), or None.
    """
    return "decision" if is_decision_model_pool(task_llm) else "standard"


@validate
def check_task_predictor_matches_model(*, task_predictor_name: str, task_llm: Any) -> None:
    """Raise when an explicit predictor contradicts the one the task model requires.

    Aliases resolve through the registry, so ``"default"`` and ``"standard"``
    are the same predictor. Unstamped (caller-owned) pools and ``None`` carry
    no model to check against, so any explicit predictor is accepted.
    """
    if task_llm is None or "_promptmoo_model_config" not in vars(task_llm):
        return
    required_name: str = resolve_task_predictor_name(task_llm=task_llm)
    if TaskPredictor.get_subclass(task_predictor_name) is not TaskPredictor.get_subclass(required_name):
        raise ValueError(
            f"task_predictor {task_predictor_name!r} contradicts the task model "
            f"{vars(task_llm)['_promptmoo_model_config']['name']!r}, which requires {required_name!r}. "
            f"Omit task_predictor to derive it from the task model."
        )
