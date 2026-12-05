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
    OpenAIChoiceAnswer,
    OpenAIDecisionAnswer,
    OpenAIDecisionResponse,
    OpenAIPredicateAnswer,
    OpenAIRefusalAnswer,
    OpenAIScoreAnswer,
)
from morphic import Registry, Typed, validate
from morphic.typed import format_exception_msg
from pydantic import SkipValidation

from .config import moose_config
from .data_structures import Batch, DatasetSample, PredictionResult, TaskInstruction
from .llm_utils import apply_prompt_suffix
from .prompt_template import PromptTemplate
from .runtime_config import is_decision_model
from .task_output_spec import (
    FloatRangeOutputSpec,
    OrdinalIntOutputSpec,
    TaskCriteriaLabels,
    TaskOutputSpec,
    resolve_task_criteria,
    task_criteria_labels,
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


def _normalized_response_value(value: Any) -> tuple[str, Any]:
    """Normalize scalar numeric strings and labels for output-class matching."""
    if isinstance(value, bool):
        return "bool", value
    if isinstance(value, (int, float)):
        return "number", float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return "number", float(text)
        except ValueError:
            return "string", text.casefold()
    return "other", value


def _choice_confidence(probabilities: List[float]) -> Optional[float]:
    """Compute normalized top-class confidence from a probability vector."""
    count: int = len(probabilities)
    if count <= 1:
        return None
    return (max(probabilities) - 1 / count) / (1 - 1 / count)


def _standard_response_json(
    *,
    raw_response: str,
    parsed: Dict[str, Any],
    prompt_template: PromptTemplate,
    task_output_specs: Optional[Dict[str, TaskOutputSpec]],
) -> str:
    """Preserve the model completion and add one-hot class probabilities per task."""
    mappings = prompt_template.task_output_mappings
    specs = task_output_specs or {}
    answers: List[Dict[str, Any]] = []
    for task in prompt_template.tasks:
        task_name: str = task.task_name
        spec: Optional[TaskOutputSpec] = specs.get(task_name)
        mapping: Optional[Dict[str, int]] = mappings.get(task_name) or None
        generated: Any = parsed.get(task_name)

        if mapping is not None:
            question_type: Optional[str] = "choice"
            class_labels: List[str] = list(mapping)
            class_values: List[Any] = list(mapping.values())
        elif spec is not None:
            label_info: TaskCriteriaLabels = task_criteria_labels(spec=spec, mapping=None)
            question_type = label_info.question_type
            class_labels = label_info.labels
            class_values = (
                list(range(spec.min_val, spec.max_val + 1))
                if isinstance(spec, OrdinalIntOutputSpec)
                else list(class_labels)
            )
        else:
            question_type = None
            class_labels = []
            class_values = []

        winner: Optional[int] = None
        if mapping is not None and isinstance(generated, str):
            matching_labels = [
                index for index, label in enumerate(class_labels)
                if label.casefold() == generated.strip().casefold()
            ]
            if len(matching_labels) == 1:
                winner = matching_labels[0]
        else:
            matches = [
                index for index, value in enumerate(class_values)
                if _normalized_response_value(generated) == _normalized_response_value(value)
            ]
            if len(matches) == 1:
                winner = matches[0]

        probabilities: List[float] = [
            1.0 if index == winner else 0.0 for index in range(len(class_labels))
        ]
        answer_type: str = question_type or "value"
        answer: Dict[str, Any] = {"name": task_name, "type": answer_type}
        if answer_type == "choice":
            answer["choice"] = class_labels[winner] if winner is not None else generated
            answer["probabilities"] = [
                {"value": label, "probability": probabilities[index]}
                for index, label in enumerate(class_labels)
            ]
        elif answer_type == "score":
            answer["score"] = class_values[winner] if winner is not None else generated
            answer["probabilities"] = [
                {"label": label, "value": class_values[index],
                 "probability": probabilities[index]}
                for index, label in enumerate(class_labels)
            ]
        else:
            answer["value"] = generated
            answer["probabilities"] = []
        answer["confidence"] = (
            _choice_confidence(probabilities) if winner is not None else None
        )
        answers.append(answer)

    return json.dumps(
        {"raw_output": raw_response, "answers": answers},
        sort_keys=True, ensure_ascii=False, default=str,
    )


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
        task_output_specs: Optional[Dict[str, TaskOutputSpec]] = None,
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
        ).result(timeout=moose_config.defaults.batch_invocation_timeout)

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
                    raw_response=_standard_response_json(
                        raw_response=response if isinstance(response, str) else str(response),
                        parsed=outputs,
                        prompt_template=prompt_template,
                        task_output_specs=task_output_specs,
                    ),
                )
            )
        if num_failed_parsing >= len(batch.samples) * failure_tolerance:
            raise ValueError(
                f"Too many task responses failed to parse: {num_failed_parsing} out of {len(batch.samples)}"
            )
        return results


# OpenAI Decisions accepts at most 10 levels per score question (litellm OpenAIScoreQuestion).
_MAX_SCORE_LEVELS: int = 10


class _DecisionQuestionPlan(Typed):
    """How one task is asked as an OpenAI Decisions question and how its answer is decoded.

    ``answer_values`` maps each choice value (choice questions) or each level
    index as a string (score questions) to the task output.
    """

    task_name: str
    question: Dict[str, Any]
    answer_values: Dict[str, Union[int, str]]


class DecisionTaskPredictor(TaskPredictor):
    """Predicts with a decision model (e.g. ``typesafe/jev-latest``) via the OpenAI Decisions format.

    One request per sample, with one named question per task. The question
    type is derived from the task's output spec and label mapping; the
    instructions are the prompt's ``prefix`` and ``evaluation_directive`` plus
    the per-task ``instruction`` (the text the optimizer edits), and each frozen
    label becomes a choice or score level carrying its criterion description.
    A binary task whose spec declares ``question_type: noul`` becomes one
    yes/no statement instead, decoded by thresholding its probability at 0.5.
    The prompt's ``skeleton`` and JSON output format are excluded because the
    typed question replaces them.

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
        """Generate predictions for a batch with one decision request per sample.

        Args:
            batch: Batch of dataset samples.
            prompt_template: Current prompt template.
            llm_pool: Decision-model pool (``call_decision_batch``).
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug.
            failure_tolerance: Raise when at least this fraction of samples
                has a refused, missing or undecodable answer.
            task_output_specs: Output spec per task; decides each question type.
            input_col_labels: Display label per input column, used to render
                each sample as ``{label}: {value}`` input lines.
            **kwargs: Algorithm-specific context (unused).

        Returns:
            One PredictionResult per sample, in batch order.

        Raises:
            ValueError: Before any API call, when a task has no spec, a spec
                cannot be asked as a decision question, an input column has
                no label, or the prompt has more than 128 tasks.
        """
        plans: List[_DecisionQuestionPlan] = self._plan_questions(
            prompt_template=prompt_template,
            task_output_specs=task_output_specs,
        )
        questions: List[Dict[str, Any]] = [plan.question for plan in plans]
        inputs: List[str] = [
            self._sample_input(sample=sample, input_col_labels=input_col_labels)
            for sample in batch.samples
        ]
        responses: List[OpenAIDecisionResponse] = llm_pool.call_decision_batch(
            inputs,
            questions=questions,
            verbosity=verbosity,
        ).result(timeout=moose_config.defaults.batch_invocation_timeout)
        if len(responses) != len(inputs):
            raise ValueError(
                f"Decision pool returned {len(responses)} responses for {len(inputs)} inputs."
            )

        results: List[PredictionResult] = []
        num_failed: int = 0
        for sample, decision_input, response in zip(batch.samples, inputs, responses):
            sample: DatasetSample
            decision_input: str
            response: OpenAIDecisionResponse
            answers_by_name: Dict[Optional[str], OpenAIDecisionAnswer] = {
                answer.name: answer for answer in response.answers
            }
            task_outputs: Dict[str, Union[int, str]] = {}
            errors: List[str] = []
            for plan in plans:
                try:
                    task_outputs[plan.task_name] = self._decode_answer(plan=plan, answers_by_name=answers_by_name)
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
                        {"input": decision_input, "questions": questions},
                        sort_keys=True, ensure_ascii=False, default=str,
                    ),
                    task_outputs=task_outputs,
                    raw_response=json.dumps(
                        response.model_dump(mode="json"),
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
    def _sample_input(*, sample: DatasetSample, input_col_labels: Dict[str, str]) -> str:
        """Render the sample as ``{label}: {value}`` lines, as vanilla task LLMs see it."""
        lines: List[str] = []
        for column, value in sample.inputs.items():
            if column not in input_col_labels:
                raise ValueError(
                    f"Input column {column!r} of sample {sample.sample_id!r} has no label in "
                    f"input_col_labels. Available labels: {input_col_labels}."
                )
            lines.append(f"{input_col_labels[column]}: {value}")
        return "\n".join(lines)

    @classmethod
    def _plan_questions(
        cls,
        *,
        prompt_template: PromptTemplate,
        task_output_specs: Dict[str, TaskOutputSpec],
    ) -> List[_DecisionQuestionPlan]:
        if len(prompt_template.tasks) > MAX_DECISION_QUESTIONS:
            raise ValueError(
                f"Decision models accept at most {MAX_DECISION_QUESTIONS} questions per request; "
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
            task_instruction: TaskInstruction = prompt_template.instruction[task.task_name]
            instructions: str = "\n\n".join([*preamble, task_instruction.instructions])
            mapping: Optional[Dict[str, int]] = prompt_template.task_output_mappings.get(task.task_name)
            plans.append(
                cls._plan_question(
                    task_name=task.task_name,
                    spec=task_output_specs[task.task_name],
                    mapping=mapping if mapping is not None and len(mapping) > 0 else None,
                    instructions=instructions,
                    prompt_criteria=task_instruction.criteria,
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
        prompt_criteria: Dict[str, Optional[str]],
    ) -> _DecisionQuestionPlan:
        """Build one OpenAI Decisions question from the frozen labels and the prompt's criteria.

        The question type and labels come from ``task_criteria_labels``, the
        same derivation the optimizer's prompt schema uses. A prompt whose
        criteria keys are exactly the frozen labels (resolved or optimized)
        is used as-is, so an optimizer-set ``None`` stays ``None``; otherwise
        descriptions resolve prompt-first, then from the spec's criteria.
        Each label becomes a choice ``{value, description}`` or a score level
        ``{label, description}``; a ``None`` description is omitted. A task
        whose spec declares ``question_type: noul`` becomes one yes/no
        ``predicate`` question whose instructions end with the two labels'
        descriptions as ``Yes: ...`` and ``No: ...`` lines.
        """
        if isinstance(spec, FloatRangeOutputSpec):
            raise ValueError(
                f"Task {task_name!r} has a {type(spec).__name__} ({spec.min_val} to {spec.max_val}); "
                f"decision models only answer discrete questions. Use an ordinal or categorical spec."
            )
        frozen: TaskCriteriaLabels = task_criteria_labels(spec=spec, mapping=mapping)
        if list(prompt_criteria.keys()) == frozen.labels:
            descriptions: Dict[str, Optional[str]] = dict(prompt_criteria)
        else:
            descriptions = resolve_task_criteria(
                task_name=task_name, spec=spec, mapping=mapping, prompt_criteria=prompt_criteria,
            )
        if frozen.question_type == "noul":
            # One yes/no statement per criterion. The answer is the probability
            # that the first frozen label applies, thresholded in _decode_answer.
            # The OpenAI Decisions format asks it as a "predicate" question, which
            # has no criteria field, so the label definitions join the instructions.
            code: Dict[str, Union[int, str]] = (
                dict(mapping) if mapping is not None else {label: label for label in frozen.labels}
            )
            criteria_lines: List[str] = [
                f"{answer}: {description}"
                for answer, description in (
                    ("Yes", descriptions[frozen.labels[0]]),
                    ("No", descriptions[frozen.labels[1]]),
                )
                if description is not None
            ]
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "predicate",
                    "name": task_name,
                    "instructions": "\n".join([instructions, *criteria_lines]),
                },
                answer_values={"true": code[frozen.labels[0]], "false": code[frozen.labels[1]]},
            )
        if frozen.question_type == "choice":
            # Label mappings (e.g. WildGuard harmful:0 / unharmful:1) keep label
            # semantics explicit as a choice; the answer maps back to its code.
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "choice",
                    "name": task_name,
                    "instructions": instructions,
                    "choices": [
                        cls._described(key="value", label=label, description=descriptions[label])
                        for label in frozen.labels
                    ],
                },
                answer_values=dict(mapping) if mapping is not None else {label: label for label in frozen.labels},
            )
        elif frozen.question_type == "score":
            cls._check_score_levels(task_name=task_name, spec=spec, num_levels=len(frozen.labels))
            level_values: List[Union[int, str]] = (
                list(range(spec.min_val, spec.max_val + 1))
                if isinstance(spec, OrdinalIntOutputSpec)
                else list(frozen.labels)
            )
            return _DecisionQuestionPlan(
                task_name=task_name,
                question={
                    "type": "score",
                    "name": task_name,
                    "instructions": instructions,
                    "levels": [
                        cls._described(key="label", label=label, description=descriptions[label])
                        for label in frozen.labels
                    ],
                },
                answer_values={str(index): value for index, value in enumerate(level_values)},
            )
        else:
            raise ValueError(
                f"Task {task_name!r} has unsupported output spec {type(spec).__name__} for "
                f"DecisionTaskPredictor (question type {frozen.question_type!r}). Supported: "
                f"OrdinalIntOutputSpec, OrdinalStrOutputSpec, CategoricalOutputSpec, BinaryOutputSpec."
            )

    @staticmethod
    def _described(*, key: str, label: str, description: Optional[str]) -> Dict[str, str]:
        """A choice option (``key="value"``) or score level (``key="label"``), omitting a ``None`` description."""
        if description is None:
            return {key: label}
        return {key: label, "description": description}

    @staticmethod
    def _check_score_levels(*, task_name: str, spec: TaskOutputSpec, num_levels: int) -> None:
        if num_levels > _MAX_SCORE_LEVELS:
            raise ValueError(
                f"Task {task_name!r} has a {type(spec).__name__} with {num_levels} levels; "
                f"decision score questions allow at most {_MAX_SCORE_LEVELS}. "
                f"Use fewer levels or add a label mapping (asked as a choice question)."
            )

    @staticmethod
    def _decode_answer(
        *, plan: _DecisionQuestionPlan, answers_by_name: Dict[Optional[str], OpenAIDecisionAnswer],
    ) -> Union[int, str]:
        if plan.task_name not in answers_by_name:
            raise ValueError(
                f"Task {plan.task_name!r}: no answer returned. "
                f"Answered tasks: {list(answers_by_name.keys())}."
            )
        answer: OpenAIDecisionAnswer = answers_by_name[plan.task_name]
        if isinstance(answer, OpenAIRefusalAnswer):
            raise ValueError(f"Task {plan.task_name!r}: the model refused to answer.")
        question_type: object = plan.question["type"]
        if question_type == "choice":
            if not isinstance(answer, OpenAIChoiceAnswer):
                raise ValueError(f"Task {plan.task_name!r}: expected a choice answer, received {answer!r}.")
            if not isinstance(answer.choice, str):
                raise ValueError(
                    f"Task {plan.task_name!r}: expected a string choice, received {answer.choice!r}."
                )
            key: str = answer.choice
        elif question_type == "predicate":
            if not isinstance(answer, OpenAIPredicateAnswer):
                raise ValueError(f"Task {plan.task_name!r}: expected a predicate answer, received {answer!r}.")
            key = "true" if answer.probability >= 0.5 else "false"
        elif question_type == "score":
            if not isinstance(answer, OpenAIScoreAnswer):
                raise ValueError(f"Task {plan.task_name!r}: expected a score answer, received {answer!r}.")
            if len(answer.probabilities) == 0:
                raise ValueError(f"Task {plan.task_name!r}: score answer has no level probabilities.")
            key = str(max(answer.probabilities, key=lambda item: item.probability).value)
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
    """Whether a PromptMOO-built pool (stamped with ``_moose_model_config``) serves a decision model.

    Unstamped, caller-owned pools (test doubles) and ``None`` are not decision
    pools: there is no model name to check.
    """
    if llm_pool is None or "_moose_model_config" not in vars(llm_pool):
        return False
    return is_decision_model(model_name=vars(llm_pool)["_moose_model_config"]["name"])


@validate
def resolve_task_predictor_name(*, task_llm: Any) -> str:
    """The task predictor a task pool needs: ``"decision"`` for decision models, else ``"standard"``.

    The model name comes from the ``_moose_model_config`` stamp set by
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
    if task_llm is None or "_moose_model_config" not in vars(task_llm):
        return
    required_name: str = resolve_task_predictor_name(task_llm=task_llm)
    if TaskPredictor.get_subclass(task_predictor_name) is not TaskPredictor.get_subclass(required_name):
        raise ValueError(
            f"task_predictor {task_predictor_name!r} contradicts the task model "
            f"{vars(task_llm)['_moose_model_config']['name']!r}, which requires {required_name!r}. "
            f"Omit task_predictor to derive it from the task model."
        )
