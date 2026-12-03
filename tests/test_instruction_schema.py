"""Tests for the shared structured optimizer contract (instruction_schema)."""

import json
from typing import Dict, List

import pytest

from prompt_moose.data_structures import Task, TaskInstruction
from prompt_moose.instruction_schema import (
    FROZEN_LABELS_NOTE,
    carry_instruction_criteria,
    parse_structured_instructions,
    render_output_schema,
)
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.task_output_spec import TaskOutputSpec

_HARM: Task = Task(task_name="harm", task_description="Harm label", gt_col="harm")
_QUALITY: Task = Task(task_name="quality", task_description="Quality score", gt_col="quality")


def _prompt() -> PromptTemplate:
    """Resolved prompt: harm is a choice over mapped labels, quality a 0..2 score."""
    prompt: PromptTemplate = PromptTemplate(
        skeleton="Return JSON.",
        tasks=[_HARM, _QUALITY],
        instruction={
            "harm": {"instructions": "Label harm.", "criteria": {"harmful": "Enables wrongdoing."}},
            "quality": "Score quality.",
        },
        input_col_labels={"text": "Text"},
        task_output_mappings={"harm": {"harmful": 0, "unharmful": 1}},
    )
    return prompt.with_resolved_criteria(task_output_specs={
        "harm": TaskOutputSpec.ordinal_int(min_val=0, max_val=1),
        "quality": TaskOutputSpec.ordinal_int(min_val=0, max_val=2),
    })


def _response(instructions: Dict[str, object]) -> str:
    return json.dumps({"instructions": instructions})


@pytest.mark.unit
class TestParseStructuredInstructions:
    def test_structured_response_parses_every_task(self) -> None:
        parsed: Dict[str, TaskInstruction] = parse_structured_instructions(
            response=_response({
                "harm": {"instructions": "New harm.", "criteria": {"harmful": "A", "unharmful": "B"}},
                "quality": {"instructions": "New quality.", "criteria": {"0": "Bad", "1": None, "2": "Good"}},
            }),
            prompt=_prompt(), tasks=[_HARM, _QUALITY],
        )
        assert parsed["harm"] == TaskInstruction(instructions="New harm.", criteria={"harmful": "A", "unharmful": "B"})
        assert parsed["quality"].criteria == {"0": "Bad", "1": None, "2": "Good"}

    def test_plain_string_carries_current_criteria(self) -> None:
        parsed: Dict[str, TaskInstruction] = parse_structured_instructions(
            response=_response({"harm": "Plain harm.", "quality": "Plain quality."}),
            prompt=_prompt(), tasks=[_HARM, _QUALITY],
        )
        assert parsed["harm"] == TaskInstruction(
            instructions="Plain harm.", criteria={"harmful": "Enables wrongdoing.", "unharmful": None},
        )

    def test_extra_or_renamed_label_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown label.*'safe'"):
            parse_structured_instructions(
                response=_response({
                    "harm": {"instructions": "x", "criteria": {"harmful": "A", "safe": "B"}},
                    "quality": "y",
                }),
                prompt=_prompt(), tasks=[_HARM, _QUALITY],
            )

    def test_missing_label_filled_and_frozen_order_reimposed(self) -> None:
        parsed: Dict[str, TaskInstruction] = parse_structured_instructions(
            response=_response({
                "harm": {"instructions": "x", "criteria": {"unharmful": "Safe."}},
                "quality": {"instructions": "y", "criteria": {"2": "Top", "0": "Low"}},
            }),
            prompt=_prompt(), tasks=[_HARM, _QUALITY],
        )
        assert list(parsed["harm"].criteria.items()) == [("harmful", "Enables wrongdoing."), ("unharmful", "Safe.")]
        assert list(parsed["quality"].criteria.keys()) == ["0", "1", "2"]

    def test_missing_task_raises(self) -> None:
        with pytest.raises(ValueError, match="missing: \\['quality'\\]"):
            parse_structured_instructions(
                response=_response({"harm": "x"}), prompt=_prompt(), tasks=[_HARM, _QUALITY],
            )

    def test_single_task_accepts_bare_object(self) -> None:
        parsed: Dict[str, TaskInstruction] = parse_structured_instructions(
            response=json.dumps({"instructions": "Only harm.", "criteria": {"unharmful": "Safe."}}),
            prompt=_prompt(), tasks=[_HARM],
        )
        assert parsed == {"harm": TaskInstruction(
            instructions="Only harm.", criteria={"harmful": "Enables wrongdoing.", "unharmful": "Safe."},
        )}


@pytest.mark.unit
class TestRenderAndCarry:
    def test_output_schema_lists_exact_frozen_labels(self) -> None:
        schema: str = render_output_schema(prompt=_prompt(), tasks=[_HARM, _QUALITY])
        payload: Dict[str, Dict[str, Dict[str, object]]] = json.loads(schema.split("\n" + FROZEN_LABELS_NOTE)[0])
        assert list(payload["instructions"]["harm"]["criteria"]) == ["harmful", "unharmful"]
        assert list(payload["instructions"]["quality"]["criteria"]) == ["0", "1", "2"]
        assert schema.endswith(FROZEN_LABELS_NOTE)

    def test_carry_keeps_criteria_for_text_only_rewrites(self) -> None:
        carried: Dict[str, TaskInstruction] = carry_instruction_criteria(
            prompt=_prompt(), instructions={"harm": "Rewritten.", "quality": "Also rewritten."},
        )
        assert carried["harm"].criteria == {"harmful": "Enables wrongdoing.", "unharmful": None}
        assert carried["quality"].instructions == "Also rewritten."
