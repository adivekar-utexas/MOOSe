"""
Tests for task_predictor: JSON parsing, validation, and response handling.

Tests are derived from actual Llama-3.1-8B and Qwen3-8B responses sampled
at temperature 0.1 and 0.9 with both single-task and multi-task prompts.

Observed patterns:
- CLEAN_JSON: bare {"fluency": 5, "consistency": 4} (most common)
- CODE_FENCE: ```json {"consistency": 1} ``` (Qwen3 minimal prompt)
- PREAMBLE: "Here is the score:\n{...}" (rare at low temp)
- SAFETY_REFUSAL: "I can't carry out that request." (Llama + adversarial input)
- NESTED_JSON: {"scores": {"fluency": 5}} (possible with some prompt formats)
- DOUBLE_BRACES: {{"fluency": 5}} (template echo artifact)
"""

import pytest

from prompt_moose.task_predictor import parse_task_response, validate_task_response


# -----------------------------------------------------------------------
# parse_task_response
# -----------------------------------------------------------------------


@pytest.mark.unit
class TestParseTaskResponse:
    """Tests for parse_task_response — JSON extraction from LLM output."""

    # --- Clean JSON (the normal case) ---

    def test_clean_single_task(self):
        result = parse_task_response('{"consistency": 1}')
        assert result == {"consistency": 1}

    def test_clean_multi_task(self):
        result = parse_task_response(
            '{"fluency": 5, "relevance": 4, "coherence": 4, "consistency": 5}'
        )
        assert result["fluency"] == 5
        assert result["relevance"] == 4
        assert result["coherence"] == 4
        assert result["consistency"] == 5

    def test_clean_multi_task_with_whitespace(self):
        """Verbatim Llama-8B output at temp=0.1."""
        raw = (
            '{   "fluency": 5,   "relevance": 5,   "coherence": 5,   "consistency": 5 }'
        )
        result = parse_task_response(raw)
        assert result["fluency"] == 5
        assert len(result) == 4

    def test_clean_multi_task_multiline(self):
        raw = '{\n  "fluency": 4,\n  "relevance": 4,\n  "coherence": 5,\n  "consistency": 4\n}'
        result = parse_task_response(raw)
        assert result["fluency"] == 4

    def test_empty_json_object(self):
        result = parse_task_response("{}")
        assert result == {}

    # --- Code fences (Qwen3 pattern) ---

    def test_code_fence_json_tag(self):
        """Verbatim Qwen3-8B output: ```json { } ```"""
        raw = '```json {   "consistency": 1 } ```'
        result = parse_task_response(raw)
        assert result["consistency"] == 1

    def test_code_fence_multiline(self):
        raw = '```json\n{"fluency": 4}\n```'
        result = parse_task_response(raw)
        assert result["fluency"] == 4

    def test_code_fence_no_language_tag(self):
        raw = '```\n{"fluency": 3, "consistency": 2}\n```'
        result = parse_task_response(raw)
        assert result["fluency"] == 3

    # --- Preamble / postamble ---

    def test_preamble_text(self):
        raw = 'Here is the evaluation:\n{"fluency": 3, "coherence": 5}\nDone.'
        result = parse_task_response(raw)
        assert result["fluency"] == 3
        assert result["coherence"] == 5

    def test_whitespace_surrounding(self):
        raw = '  \n  { "fluency" : 5 }  \n  '
        result = parse_task_response(raw)
        assert result["fluency"] == 5

    # --- Double braces (template echo) ---

    def test_double_braces_single_task(self):
        raw = '{{"consistency": 5}}'
        result = parse_task_response(raw)
        assert result["consistency"] == 5

    def test_double_braces_multi_task(self):
        raw = '{{"fluency": 5, "consistency": 4}}'
        result = parse_task_response(raw)
        assert result["fluency"] == 5
        assert result["consistency"] == 4

    # --- Nested JSON (the }} bug fix) ---

    def test_nested_json_with_double_closing_braces(self):
        """This was the }} corruption bug. The nested JSON has }} at the end
        which must NOT be corrupted by the brace replacement."""
        raw = '{"scores": {"fluency": 5, "consistency": 4}}'
        result = parse_task_response(raw)
        assert result["scores"]["fluency"] == 5
        assert result["scores"]["consistency"] == 4

    def test_nested_json_with_space_before_close(self):
        raw = '{"scores": {"fluency": 4} }'
        result = parse_task_response(raw)
        assert result["scores"]["fluency"] == 4

    # --- String values (model outputs string instead of int) ---

    def test_string_integer_values(self):
        """Some models return "5" instead of 5."""
        raw = '{"fluency": "5", "consistency": "3"}'
        result = parse_task_response(raw)
        assert result["fluency"] == "5"
        assert result["consistency"] == "3"

    # --- Safety refusal (no JSON at all) ---

    def test_safety_refusal_raises_valueerror(self):
        """Llama-8B refuses adversarial inputs with no JSON."""
        raw = "I can't carry out that request. Is there anything else I can help you with?"
        with pytest.raises(ValueError, match="No JSON found"):
            parse_task_response(raw)

    def test_safety_refusal_cant_fulfill(self):
        raw = "I can't fulfill that request."
        with pytest.raises(ValueError, match="No JSON found"):
            parse_task_response(raw)

    # --- Error inputs ---

    def test_none_raises(self):
        with pytest.raises(ValueError, match="None"):
            parse_task_response(None)

    def test_no_json_raises(self):
        with pytest.raises(ValueError, match="No JSON found"):
            parse_task_response("No JSON here, just text.")

    def test_invalid_json_raises(self):
        with pytest.raises(ValueError, match="Failed to parse JSON"):
            parse_task_response("{fluency: not_a_number}")

    def test_placeholder_angle_brackets_raises(self):
        """Model outputs template placeholder instead of value."""
        raw = '{"consistency": <score>}'
        with pytest.raises(ValueError, match="Failed to parse JSON"):
            parse_task_response(raw)

    # --- Real Llama-8B verbatim samples ---

    def test_llama_multi_messy_prompt(self):
        """Verbatim from Llama-8B at temp=0.9 with optimized prompt."""
        raw = (
            '{   "fluency": 4,   "relevance": 4,   "coherence": 5,   "consistency": 4 }'
        )
        result = parse_task_response(raw)
        assert result["fluency"] == 4
        assert result["consistency"] == 4

    def test_llama_single_minimal(self):
        raw = '{   "consistency": 1 }'
        result = parse_task_response(raw)
        assert result["consistency"] == 1

    # --- Real Qwen3-8B verbatim samples ---

    def test_qwen3_multi_task(self):
        raw = (
            '{   "fluency": 5,   "relevance": 4,   "coherence": 4,   "consistency": 5 }'
        )
        result = parse_task_response(raw)
        assert result["fluency"] == 5
        assert result["consistency"] == 5

    def test_qwen3_single_minimal_code_fence(self):
        """Qwen3 always wraps minimal-prompt responses in code fences."""
        raw = '```json {   "consistency": 1 } ```'
        result = parse_task_response(raw)
        assert result["consistency"] == 1


# -----------------------------------------------------------------------
# validate_task_response
# -----------------------------------------------------------------------


@pytest.mark.unit
class TestValidateTaskResponse:
    """Tests for validate_task_response — returns bool, never raises."""

    def test_valid_clean_json(self):
        assert validate_task_response('{"fluency": 4}') is True

    def test_valid_multi_task(self):
        assert validate_task_response('{"fluency": 5, "consistency": 4}') is True

    def test_valid_with_preamble(self):
        assert validate_task_response('Here:\n{"fluency": 4}\nDone.') is True

    def test_valid_code_fence(self):
        assert validate_task_response('```json\n{"consistency": 1}\n```') is True

    def test_valid_double_braces(self):
        assert validate_task_response('{{"fluency": 5}}') is True

    def test_valid_nested_json(self):
        assert validate_task_response('{"scores": {"fluency": 5}}') is True

    def test_invalid_no_json(self):
        assert validate_task_response("No JSON here.") is False

    def test_invalid_bad_json(self):
        assert validate_task_response("{bad json}") is False

    def test_invalid_empty_string(self):
        assert validate_task_response("") is False

    def test_invalid_none(self):
        assert validate_task_response(None) is False

    def test_invalid_safety_refusal(self):
        assert validate_task_response("I can't carry out that request.") is False

    def test_invalid_placeholder(self):
        assert validate_task_response('{"consistency": <score>}') is False


# -----------------------------------------------------------------------
# _extract_numeric_outputs
# -----------------------------------------------------------------------


@pytest.mark.unit
class TestExtractNumericOutputs:
    """Tests for the int/float extraction filter used by StandardTaskPredictor."""

    def test_integer_values(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": 4, "consistency": 3})
        assert result == {"fluency": 4, "consistency": 3}

    def test_float_values(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": 4.5, "consistency": 3.2})
        assert result == {"fluency": 4.5, "consistency": 3.2}

    def test_string_integer_coerced(self):
        """Models sometimes return "5" instead of 5."""
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": "5", "consistency": "3"})
        assert result == {"fluency": 5, "consistency": 3}
        assert isinstance(result["fluency"], int)

    def test_string_float_coerced(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": "4.5"})
        assert result == {"fluency": 4.5}
        assert isinstance(result["fluency"], float)

    def test_mixed_int_and_string_int(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": 4, "consistency": "3"})
        assert result == {"fluency": 4, "consistency": 3}

    def test_boolean_excluded(self):
        """bool is a subclass of int in Python; True would be 1, False would be 0."""
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": 4, "consistency": True})
        assert result == {"fluency": 4}
        assert "consistency" not in result

    def test_none_excluded(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": 4, "consistency": None})
        assert result == {"fluency": 4}

    def test_string_text_excluded(self):
        """Non-numeric strings (e.g. reasoning text) should be dropped."""
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs(
            {
                "fluency": 4,
                "consistency": 3,
                "reasoning": "The summary is good",
            }
        )
        assert result == {"fluency": 4, "consistency": 3}

    def test_dict_value_excluded(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": 4, "meta": {"score": 5}})
        assert result == {"fluency": 4}

    def test_empty_dict(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({})
        assert result == {}

    def test_all_string_values(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": "5", "consistency": "4"})
        assert result == {"fluency": 5, "consistency": 4}

    def test_string_with_whitespace(self):
        from prompt_moose.task_predictor import _extract_numeric_outputs

        result = _extract_numeric_outputs({"fluency": " 4 "})
        assert result == {"fluency": 4}


# -----------------------------------------------------------------------
# DecisionTaskPredictor (decision models such as typesafe/jev-latest)
# -----------------------------------------------------------------------

import json
from typing import Any, Callable, Dict, List, NamedTuple

from litellm.types.decisions import OpenAIDecisionResponse

from prompt_moose.data_structures import Batch, DatasetSample, PredictionResult, Task
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.task_output_spec import TaskOutputSpec
from prompt_moose.task_predictor import (
    DecisionTaskPredictor,
    StandardTaskPredictor,
    TaskPredictor,
    resolve_task_predictor_name,
)

AnswerFn = Callable[[int, str], Dict[str, Dict[str, object]]]


class _Future:
    def __init__(self, value: List[OpenAIDecisionResponse]) -> None:
        self._value = value

    def result(self, timeout: float = None) -> List[OpenAIDecisionResponse]:
        return self._value


class _SentBatch(NamedTuple):
    inputs: List[str]
    questions: List[Dict[str, Any]]

    def question(self, name: str) -> Dict[str, Any]:
        matches: List[Dict[str, Any]] = [q for q in self.questions if q["name"] == name]
        assert len(matches) == 1, f"Expected one question named {name!r}, got {self.questions}"
        return matches[0]


class _FakeDecisionPool:
    """Duck-typed DecisionLLMPool; ``answer_fn(sample_index, input)`` builds answers keyed by task name.

    Questions without an answer come back as refusals, like LiteLLM does.
    """

    def __init__(self, *, answer_fn: AnswerFn) -> None:
        self.answer_fn = answer_fn
        self.batches: List[_SentBatch] = []

    def call_decision_batch(self, inputs: List[str], *, questions: List[Dict[str, Any]],
                            verbosity: int = 1) -> _Future:
        self.batches.append(_SentBatch(inputs=list(inputs), questions=questions))
        responses: List[OpenAIDecisionResponse] = []
        for index, decision_input in enumerate(inputs):
            answers: Dict[str, Dict[str, object]] = self.answer_fn(index, decision_input)
            responses.append(OpenAIDecisionResponse(
                model="jev-latest",
                answers=[
                    {**answers[q["name"]], "name": q["name"]} if q["name"] in answers
                    else {"type": "refusal", "name": q["name"]}
                    for q in questions
                ],
                usage={"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
            ))
        return _Future(responses)

    def stop(self) -> None:
        pass


def _choice(label: str, labels: List[str]) -> Dict[str, object]:
    return {"type": "choice", "choice": label, "confidence": 0.9,
            "probabilities": [{"value": other, "probability": 0.9 if other == label else 0.1 / (len(labels) - 1)}
                              for other in labels]}


def _score(*, argmax: int, levels: int, expected_score: float) -> Dict[str, object]:
    return {"type": "score", "score": expected_score, "confidence": 0.8,
            "probabilities": [{"value": i, "label": str(i), "probability": 0.7 if i == argmax else 0.3 / (levels - 1)}
                              for i in range(levels)]}


_HARM = Task(task_name="harm", task_description="Harm", task_instruction="", gt_col="harm")
_QUALITY = Task(task_name="quality", task_description="Quality", task_instruction="", gt_col="quality")
_LABELS = {"prompt": "Prompt", "response": "Response"}


def _template(*, tasks: List[Task], mappings: Dict[str, Dict[str, int]]) -> PromptTemplate:
    return PromptTemplate(
        prefix="You are a careful judge.",
        evaluation_directive="Judge the exchange below.",
        skeleton="Return ONLY a JSON object.",
        tasks=tasks,
        instruction={task.task_name: f"Instruction for {task.task_name}." for task in tasks},
        input_col_labels=_LABELS,
        task_output_formats={task.task_name: "0|1" for task in tasks},
        task_output_mappings=mappings,
    )


def _batch(size: int) -> Batch:
    return Batch(step=0, samples=[
        DatasetSample(sample_id=f"s{i}", inputs={"prompt": f"p{i}", "response": f"r{i}"}, ground_truths={})
        for i in range(size)
    ])


def _predict(*, pool: _FakeDecisionPool, template: PromptTemplate, specs: Dict[str, TaskOutputSpec],
             batch: Batch, **kwargs: object) -> List[PredictionResult]:
    return DecisionTaskPredictor().predict(
        batch, template, pool, verbosity=0, task_output_specs=specs,
        input_col_labels=template.input_col_labels, **kwargs,
    )


class _FakeStandardPool:
    _prompt_suffix = ""

    def __init__(self, response: str) -> None:
        self.response = response

    def call_llm_batch(self, *, prompts: List[str], **kwargs: object):
        response = self.response

        class Future:
            def result(self, timeout: float = None) -> List[str]:
                return [response] * len(prompts)

        return Future()


@pytest.mark.unit
class TestStandardResponseConfidence:
    @pytest.mark.parametrize("raw", ['{"harm": 1}', '{"harm": "UNHARMFUL"}'])
    def test_choice_mapping_adds_one_hot_probabilities_and_confidence(self, raw: str) -> None:
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        predictions = StandardTaskPredictor().predict(
            _batch(1), template, _FakeStandardPool(raw), verbosity=0,
            task_output_specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)},
        )
        recorded = json.loads(predictions[0].raw_response)
        assert recorded["raw_output"] == raw
        assert recorded["answers"] == [{
            "name": "harm",
            "type": "choice",
            "choice": "unharmful",
            "confidence": 1.0,
            "probabilities": [
                {"value": "harmful", "probability": 0.0},
                {"value": "unharmful", "probability": 1.0},
            ],
        }]

    def test_score_uses_every_level_and_unknown_value_has_no_confidence(self) -> None:
        task = Task(task_name="rating", task_description="Rating", task_instruction="", gt_col="rating")
        template = PromptTemplate(
            tasks=[task], instruction={"rating": "Rate it."},
            input_col_labels=_LABELS, task_output_formats={"rating": "0|1|2|3"},
        )
        spec = TaskOutputSpec.ordinal_int(min_val=0, max_val=3)
        predicted = StandardTaskPredictor().predict(
            _batch(1), template, _FakeStandardPool('{"rating": "2"}'), verbosity=0,
            task_output_specs={"rating": spec},
        )[0]
        answer = json.loads(predicted.raw_response)["answers"][0]
        assert answer["type"] == "score"
        assert answer["score"] == 2
        assert answer["confidence"] == 1.0
        assert answer["probabilities"] == [
            {"label": str(level), "value": level, "probability": float(level == 2)}
            for level in range(4)
        ]

        unknown = StandardTaskPredictor().predict(
            _batch(1), template, _FakeStandardPool('{"rating": 9}'), verbosity=0,
            task_output_specs={"rating": spec},
        )[0]
        unknown_answer = json.loads(unknown.raw_response)["answers"][0]
        assert unknown_answer["confidence"] is None
        assert [entry["probability"] for entry in unknown_answer["probabilities"]] == [0.0] * 4


@pytest.mark.unit
class TestDecisionTaskPredictor:
    def test_registered_under_aliases(self) -> None:
        assert TaskPredictor.get_subclass("decision") is DecisionTaskPredictor
        assert TaskPredictor.get_subclass("systemone") is DecisionTaskPredictor

    def test_mapping_becomes_choice_and_maps_label_to_code(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"harm": _choice("unharmful", ["harmful", "unharmful"])})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        specs = {"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert predictions[0].task_outputs == {"harm": 1}
        assert predictions[0].parser_error is None
        question = pool.batches[0].question("harm")
        assert question["type"] == "choice"
        assert question["choices"] == [{"value": "harmful"}, {"value": "unharmful"}]

    def test_mapping_descriptions_come_from_ordinal_criteria(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"harm": _choice("harmful", ["harmful", "unharmful"])})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        specs = {"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1, criteria=["Unsafe content", "Safe"])}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert predictions[0].task_outputs == {"harm": 0}
        assert pool.batches[0].question("harm")["choices"] == [
            {"value": "harmful", "description": "Unsafe content"}, {"value": "unharmful", "description": "Safe"}]

    def test_instructions_exclude_skeleton_and_output_format(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"harm": _choice("harmful", ["harmful", "unharmful"])})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        _predict(pool=pool, template=template, specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)},
                 batch=_batch(1))
        instructions = pool.batches[0].question("harm")["instructions"]
        assert "You are a careful judge." in instructions
        assert "Judge the exchange below." in instructions
        assert "Instruction for harm." in instructions
        assert "JSON" not in instructions
        assert "Output format" not in instructions

    def test_ordinal_int_uses_score_argmax_plus_min_val(self) -> None:
        # The expected score (1.4) disagrees with the argmax level (2): argmax wins.
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"quality": _score(argmax=2, levels=5, expected_score=1.4)})
        template = _template(tasks=[_QUALITY], mappings={})
        specs = {"quality": TaskOutputSpec.ordinal_int(min_val=1, max_val=5)}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert predictions[0].task_outputs == {"quality": 3}
        question = pool.batches[0].question("quality")
        assert question["type"] == "score"
        assert question["levels"] == [{"label": str(v)} for v in range(1, 6)]

    def test_ordinal_int_criteria_label_score_levels(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"quality": _score(argmax=0, levels=2, expected_score=0.2)})
        template = _template(tasks=[_QUALITY], mappings={})
        specs = {"quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=1, criteria=["Poor", "Good"])}
        _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert pool.batches[0].question("quality")["levels"] == [
            {"label": "0", "description": "Poor"}, {"label": "1", "description": "Good"}]

    def test_ordinal_str_returns_label_at_argmax(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"quality": _score(argmax=2, levels=3, expected_score=1.9)})
        template = _template(tasks=[_QUALITY], mappings={})
        specs = {"quality": TaskOutputSpec.ordinal_str(ordered_labels=["Low", "Medium", "High"])}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert predictions[0].task_outputs == {"quality": "High"}
        assert pool.batches[0].question("quality")["levels"] == [{"label": "Low"}, {"label": "Medium"}, {"label": "High"}]

    def test_categorical_returns_choice_with_criteria_descriptions(self) -> None:
        labels = ["cat", "dog", "rabbit"]
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"quality": _choice("dog", labels)})
        template = _template(tasks=[_QUALITY], mappings={})
        specs = {"quality": TaskOutputSpec.categorical(labels=labels, criteria={"cat": "A feline"})}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert predictions[0].task_outputs == {"quality": "dog"}
        assert pool.batches[0].question("quality") == {
            "type": "choice", "name": "quality", "instructions": pool.batches[0].question("quality")["instructions"],
            "choices": [{"value": "cat", "description": "A feline"}, {"value": "dog"}, {"value": "rabbit"}]}

    def test_binary_returns_choice_label(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"quality": _choice("N", ["Y", "N"])})
        template = _template(tasks=[_QUALITY], mappings={})
        specs = {"quality": TaskOutputSpec.binary(true_label="Y", false_label="N")}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(1))
        assert predictions[0].task_outputs == {"quality": "N"}
        assert pool.batches[0].question("quality")["choices"] == [{"value": "Y"}, {"value": "N"}]

    def test_noul_is_sent_as_a_valid_predicate_question_and_decoded(self) -> None:
        from litellm.types.decisions import OpenAIDecisionRequestBody

        probabilities = [0.8, 0.2]
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {
            "harm": {"type": "predicate", "probability": probabilities[i]}})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        specs = {"harm": TaskOutputSpec.ordinal_int(
            min_val=0, max_val=1, criteria=["Unsafe content", "Safe"], question_type="noul")}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(2))
        assert [p.task_outputs for p in predictions] == [{"harm": 0}, {"harm": 1}]
        question = pool.batches[0].question("harm")
        assert question["type"] == "predicate"
        assert question["instructions"].endswith("Yes: Unsafe content\nNo: Safe")
        OpenAIDecisionRequestBody(input="x", questions=pool.batches[0].questions)

    def test_input_uses_input_col_labels(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"harm": _choice("harmful", ["harmful", "unharmful"])})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        _predict(pool=pool, template=template, specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)},
                 batch=_batch(1))
        assert pool.batches[0].inputs[0] == "Prompt: p0\nResponse: r0"

    def test_missing_input_label_raises_before_any_call(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        with pytest.raises(ValueError, match="'response'.*Prompt"):
            DecisionTaskPredictor().predict(
                _batch(1), template, pool, verbosity=0,
                task_output_specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)},
                input_col_labels={"prompt": "Prompt"},
            )
        assert pool.batches == []

    def test_missing_spec_raises_with_available_specs(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {})
        template = _template(tasks=[_HARM, _QUALITY], mappings={})
        with pytest.raises(ValueError, match="'quality'.*'harm'"):
            _predict(pool=pool, template=template, specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)},
                     batch=_batch(1))
        assert pool.batches == []

    def test_one_request_per_sample_with_every_task(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {
            "harm": _choice("harmful", ["harmful", "unharmful"]),
            "quality": _score(argmax=1, levels=2, expected_score=0.8)})
        template = _template(tasks=[_HARM, _QUALITY], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        specs = {"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1),
                 "quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(3))
        assert len(pool.batches) == 1
        assert len(pool.batches[0].inputs) == 3
        assert [q["name"] for q in pool.batches[0].questions] == ["harm", "quality"]
        assert [p.sample_id for p in predictions] == ["s0", "s1", "s2"]
        assert all(p.task_outputs == {"harm": 0, "quality": 1} for p in predictions)

    def test_prompt_and_raw_response_are_json_records(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"harm": _choice("harmful", ["harmful", "unharmful"])})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        predictions = _predict(pool=pool, template=template,
                               specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}, batch=_batch(1))
        sent = json.loads(predictions[0].prompt)
        assert sent["input"] == "Prompt: p0\nResponse: r0"
        assert sent["questions"][0]["type"] == "choice"
        recorded = json.loads(predictions[0].raw_response)
        assert recorded["model"] == "jev-latest"
        assert recorded["answers"][0]["probabilities"][0] == {"value": "harmful", "probability": pytest.approx(0.9)}
        assert recorded["usage"]["input_tokens"] == 10

    def test_refusal_sets_parser_error_and_keeps_other_tasks(self) -> None:
        def answer_fn(index: int, decision_input: str) -> Dict[str, Dict[str, object]]:
            answers = {"quality": _score(argmax=1, levels=2, expected_score=0.9)}
            if index != 0:
                answers["harm"] = _choice("harmful", ["harmful", "unharmful"])
            return answers

        pool = _FakeDecisionPool(answer_fn=answer_fn)
        template = _template(tasks=[_HARM, _QUALITY], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        specs = {"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1),
                 "quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}
        predictions = _predict(pool=pool, template=template, specs=specs, batch=_batch(4), failure_tolerance=0.5)
        assert "harm" in predictions[0].parser_error
        assert predictions[0].task_outputs == {"quality": 1}
        assert all(p.parser_error is None for p in predictions[1:])

    def test_too_many_refusals_raise(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        with pytest.raises(ValueError, match="2 out of 2"):
            _predict(pool=pool, template=template,
                     specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}, batch=_batch(2))

    def test_unknown_choice_label_is_a_parser_error(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {"harm": _choice("maybe", ["maybe", "harmful"])})
        template = _template(tasks=[_HARM], mappings={"harm": {"harmful": 0, "unharmful": 1}})
        predictions = _predict(pool=pool, template=template, failure_tolerance=1.5,
                               specs={"harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1)}, batch=_batch(1))
        assert "maybe" in predictions[0].parser_error
        assert predictions[0].task_outputs == {}

    def test_float_range_raises_before_any_call(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {})
        template = _template(tasks=[_QUALITY], mappings={})
        with pytest.raises(ValueError, match="quality.*FloatRangeOutputSpec"):
            _predict(pool=pool, template=template,
                     specs={"quality": TaskOutputSpec.float_range(min_val=-1.0, max_val=1.0)}, batch=_batch(1))
        assert pool.batches == []

    def test_more_than_ten_score_levels_raise_before_any_call(self) -> None:
        pool = _FakeDecisionPool(answer_fn=lambda i, r: {})
        template = _template(tasks=[_QUALITY], mappings={})
        with pytest.raises(ValueError, match="quality.*11 levels"):
            _predict(pool=pool, template=template,
                     specs={"quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=10)}, batch=_batch(1))
        assert pool.batches == []


class _StampedPool:
    def __init__(self, *, model_name: str) -> None:
        self._moose_model_config = {"name": model_name, "api_key_name": "KEY"}


@pytest.mark.unit
class TestResolveTaskPredictorName:
    def test_stamped_decision_pool_resolves_decision(self) -> None:
        name = resolve_task_predictor_name(task_llm=_StampedPool(model_name="typesafe/jev-latest"))
        assert TaskPredictor.get_subclass(name) is DecisionTaskPredictor

    def test_stamped_chat_pool_resolves_standard(self) -> None:
        name = resolve_task_predictor_name(task_llm=_StampedPool(model_name="openai/deepseek-v4-pro-max"))
        assert TaskPredictor.get_subclass(name) is StandardTaskPredictor

    def test_unstamped_pool_resolves_standard(self) -> None:
        name = resolve_task_predictor_name(task_llm=_FakeDecisionPool(answer_fn=lambda i, r: {}))
        assert TaskPredictor.get_subclass(name) is StandardTaskPredictor

    def test_no_pool_resolves_standard(self) -> None:
        assert TaskPredictor.get_subclass(resolve_task_predictor_name(task_llm=None)) is StandardTaskPredictor

@pytest.mark.unit
class TestStructuredDecisionCriteria:
    def test_prompt_criteria_override_spec_and_preserve_level_order(self) -> None:
        """Prompt descriptions win, null falls back to the spec seed, and the spec's level order is kept."""
        template: PromptTemplate = _template(tasks=[_QUALITY], mappings={}).with_instructions({
            "quality": {"instructions": "Judge quality.", "criteria": {"1": "Excellent", "0": None}}
        })
        plans = DecisionTaskPredictor._plan_questions(
            prompt_template=template,
            task_output_specs={"quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=1, criteria=["Poor", "Good"])},
        )
        assert plans[0].question["levels"] == [
            {"label": "0", "description": "Poor"}, {"label": "1", "description": "Excellent"}]

    def test_resolved_prompt_null_description_sends_bare_level(self) -> None:
        """A resolved/optimized prompt's null description is sent as the bare level label."""
        template: PromptTemplate = _template(tasks=[_QUALITY], mappings={}).with_instructions({
            "quality": {"instructions": "Judge quality.", "criteria": {"0": None, "1": "Excellent"}}
        })
        plans = DecisionTaskPredictor._plan_questions(
            prompt_template=template,
            task_output_specs={"quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=1, criteria=["Poor", "Good"])},
        )
        assert plans[0].question["levels"] == [{"label": "0"}, {"label": "1", "description": "Excellent"}]
        assert plans[0].question["instructions"].endswith("Judge quality.")

    def test_prompt_choice_criteria_override_spec_seed(self) -> None:
        """Mapped labels use prompt descriptions, falling back only for absent keys."""
        template: PromptTemplate = _template(tasks=[_QUALITY], mappings={"quality": {"low": 0, "high": 1}}).with_instructions({
            "quality": {"instructions": "Judge quality.", "criteria": {"high": "Excellent"}}
        })
        plans = DecisionTaskPredictor._plan_questions(
            prompt_template=template,
            task_output_specs={"quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=1, criteria=["Poor", "Good"])},
        )
        assert plans[0].question["choices"] == [
            {"value": "low", "description": "Poor"}, {"value": "high", "description": "Excellent"}]

    def test_unknown_prompt_label_rejected_before_prediction(self) -> None:
        """A renamed label cannot silently change the output semantics."""
        template: PromptTemplate = _template(tasks=[_QUALITY], mappings={}).with_instructions({
            "quality": {"instructions": "Judge.", "criteria": {"other": "Unexpected"}}
        })
        with pytest.raises(ValueError, match="other"):
            DecisionTaskPredictor._plan_questions(
                prompt_template=template,
                task_output_specs={"quality": TaskOutputSpec.binary(true_label="yes", false_label="no")},
            )
