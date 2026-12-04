"""
Prompt Template: the single data structure representing a multi-task prompt.

A ``PromptTemplate`` knows how to render itself for every audience in the
pipeline (task LLM, optimizer LLM, gradient/loss LLM, observability logs)
so that callers never need to manually assemble prompt sections.
"""

from typing import Dict, List, Optional

from morphic import Typed, validate
from pydantic import Field

from .data_structures import DatasetSample, OptimizerResult, Task, TaskInstruction
from .task_output_spec import TaskOutputSpec, resolve_task_criteria

# Artifacts store each task instruction as {instructions, criteria}; this is the
# only readable version.
PROMPT_ARTIFACT_VERSION: int = 2


class PromptTemplate(Typed):
    """Multi-task prompt template.

    Stores the frozen skeleton (evaluation directive + output format) alongside
    mutable per-task instructions and the column-label mapping needed to render
    sample data.

    Rendering methods:

    - ``render_instructions()`` — skeleton + per-task instructions (no sample
      data).  Used by gradient/loss prompts, observability logging, debug
      printing, and anywhere the instruction text is needed without sample data.
    - ``render_task_prompt(sample=...)`` — full prompt sent to the task LLM:
      instructions + formatted sample data + response marker.
    - ``render_for_optimizer()`` — instructions + placeholder sample section.
      Shown to the optimizer LLM so it sees the full structure without real data.
    - ``render_sample(sample=...)`` — just the formatted input fields for one
      sample, reusable by any component that needs to display sample data.

    Attributes:
        skeleton: Frozen evaluation directive + output constraints + JSON format.
        tasks: Ordered list of Task objects in this template.
        instruction: Per-task ``TaskInstruction`` (instruction text plus
            label-level criteria), updated by the optimizer. Plain strings
            coerce to an instruction without criteria. The criteria keys are
            the task's frozen labels once ``with_resolved_criteria`` has run.
        input_col_labels: Maps raw column names to human-readable display labels
            for the ``## Sample:`` section.
    """

    prefix: str = ""
    evaluation_directive: str = ""
    skeleton: str = ""
    tasks: List[Task]
    instruction: Dict[str, TaskInstruction]
    input_col_labels: Dict[str, str] = Field(default_factory=dict)
    task_output_formats: Dict[str, str] = Field(default_factory=dict)
    task_output_mappings: Dict[str, Dict[str, int]] = Field(default_factory=dict)

    # No @validate on the two copy builders below: their "PromptTemplate"
    # return type cannot be resolved while the class is being defined, and
    # the PromptTemplate constructor they call validates every field anyway.
    def with_instructions(self, instruction: Dict[str, TaskInstruction]) -> "PromptTemplate":
        """Validated copy with ``instruction`` replaced (strings/dicts coerce to TaskInstruction).

        Use this instead of ``model_copy(update=...)``, which skips validation
        and would leave plain strings in ``instruction``.
        """
        return PromptTemplate(**{**self.model_dump(), "instruction": instruction})

    @validate
    def task_labels(self, task_name: str) -> List[str]:
        """The frozen criteria labels of ``task_name``, in label order.

        These are the criteria keys of a prompt resolved by
        ``with_resolved_criteria``; an unresolved prompt has none.
        """
        if task_name not in self.instruction:
            raise ValueError(
                f"Task {task_name!r} not found in prompt instructions. "
                f"Available: {list(self.instruction.keys())}."
            )
        return list(self.instruction[task_name].criteria.keys())

    def with_resolved_criteria(self, *, task_output_specs: Dict[str, TaskOutputSpec]) -> "PromptTemplate":
        """Copy whose criteria keys are each task's frozen labels, in label order.

        Descriptions come from the prompt's own criteria first, then the spec's
        ``criteria``, else ``None``. Tasks without a spec keep their criteria
        unchanged (legacy datasets may omit specs).

        Raises:
            ValueError: When a task's prompt criteria name a label outside its
                frozen label set.
        """
        resolved: Dict[str, TaskInstruction] = {}
        for task_name, task_instruction in self.instruction.items():
            task_name: str
            task_instruction: TaskInstruction
            if task_name not in task_output_specs:
                resolved[task_name] = task_instruction
                continue
            resolved[task_name] = TaskInstruction(
                instructions=task_instruction.instructions,
                criteria=resolve_task_criteria(
                    task_name=task_name,
                    spec=task_output_specs[task_name],
                    mapping=self.task_output_mappings[task_name] if task_name in self.task_output_mappings else None,
                    prompt_criteria=task_instruction.criteria,
                ),
            )
        return self.with_instructions(resolved)

    def artifact(self) -> dict:
        """Self-contained portable prompt payload, independent of a training run."""
        def output_type(task_name):
            format_str = self.task_output_formats.get(task_name, "")
            parts = format_str.split("|")
            kind = "ordinal_int" if format_str and all(p.strip().lstrip("-").isdigit() for p in parts) else "categorical" if "|" in format_str else "unspecified"
            return {"type": kind, "format": format_str or None,
                    "mapping": self.task_output_mappings.get(task_name)}
        return {"artifact_version": PROMPT_ARTIFACT_VERSION, **self.model_dump(mode="json"),
                "required_inputs": list(self.input_col_labels),
                "output_types": {t.task_name: output_type(t.task_name) for t in self.tasks}}

    @classmethod
    def from_artifact(cls, payload: dict):
        payload = dict(payload)
        if "prompt_id" in payload:
            from .prompt_artifacts import validate_prompt_id
            validate_prompt_id(payload["prompt_id"])
        artifact_version: object = payload.pop("artifact_version", None)
        if artifact_version != PROMPT_ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported prompt artifact version {artifact_version!r}; "
                f"only version {PROMPT_ARTIFACT_VERSION} is readable."
            )
        instructions: object = payload.get("instruction")
        if not isinstance(instructions, dict):
            raise ValueError(f"Prompt artifact 'instruction' must be a mapping, got {instructions!r}")
        for task_name, value in instructions.items():
            if not isinstance(value, dict) or set(value) != {"instructions", "criteria"}:
                raise ValueError(
                    f"Prompt artifact instruction for task {task_name!r} must be a mapping with "
                    f"exactly the keys ['instructions', 'criteria']; got {value!r}"
                )
        inputs = payload.pop("required_inputs", None)
        payload.pop("output_types", None)
        for key in ("prompt_id", "generation_step", "compiled_prompt", "is_final", "created_at"):
            payload.pop(key, None)
        prompt = cls(**payload)
        if inputs is not None and inputs != list(prompt.input_col_labels):
            raise ValueError("Prompt input metadata does not match its column labels")
        if set(prompt.instruction) != {t.task_name for t in prompt.tasks}:
            raise ValueError("Prompt instructions do not match its tasks")
        return prompt

    @classmethod
    def load_artifact(cls, path: str):
        """Load a saved prompt YAML (prompt-config shaped, see ``prompt_artifacts``)."""
        from .prompt_artifacts import read_saved_prompt
        return cls.from_artifact(read_saved_prompt(path))

    def save_artifact(self, directory: str) -> str:
        """Content-addressed prompt YAML: identical complete prompts share one file."""
        import hashlib
        import os

        from .prompt_artifacts import canonical_prompt_content, write_saved_prompt
        digest = hashlib.sha256(canonical_prompt_content(self).encode("utf-8")).hexdigest()
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, digest + ".yaml")
        if not os.path.exists(path):
            write_saved_prompt(path, self.artifact())
        return path

    def render_instructions(self, *, task_filter: Optional[str] = None) -> str:
        """Render skeleton + output format + per-task instructions (no sample data).

        Used for: observability logging, prompt-to-prompt diffs, gradient/loss
        prompts where the caller adds its own context, debug printing.

        When ``task_output_formats`` is populated, the ``## Output format``
        section is generated dynamically from this dict (filtered by
        ``task_filter``).  When empty, the skeleton is passed through as-is
        (backward compat for callers that bake the format into the skeleton).

        Args:
            task_filter: When provided, render only the instruction AND output
                format for this task name.  Used by the TextGrad gradient
                prompt in ``separate_tasks`` mode so the gradient LLM sees a
                consistent single-task view of the forward pass (no cross-task
                leakage).  When ``None`` (default), all tasks are rendered.

        Returns:
            Formatted string: skeleton + ``## Output format:`` (if applicable)
            + ``## Instructions:`` + per-task lines.
        """
        if task_filter is not None:
            if task_filter not in self.instruction:
                raise ValueError(
                    f"PromptTemplate.render_instructions: task_filter={task_filter!r} "
                    f"not found in instruction dict. "
                    f"Available: {list(self.instruction.keys())}."
                )
            instr_str: str = f"- {task_filter}: {self.instruction[task_filter].flatten()}"
        else:
            instr_lines: List[str] = []
            for task in self.tasks:
                instr_text: str = self.instruction[task.task_name].flatten()
                instr_lines.append(f"- {task.task_name}: {instr_text}")
            instr_str = "\n".join(instr_lines)

        parts: List[str] = [text.strip() for text in
                            (self.prefix, self.evaluation_directive, self.skeleton) if text.strip()]

        mapping_lines = []
        for task in self.tasks:
            if task_filter is not None and task.task_name != task_filter:
                continue
            mapping = self.task_output_mappings.get(task.task_name, {})
            if mapping:
                values = ", ".join(f"{code} = {label}" for label, code in
                                   sorted(mapping.items(), key=lambda item: item[1]))
                mapping_lines.append(f"- {task.task_name}: {values}.")
        if mapping_lines:
            mapping_section: str = ("Use the following fixed label-to-integer mappings for the task outputs:\n"
                                    + "\n".join(mapping_lines))
            parts.append(("\n" if parts else "") + mapping_section)

        if len(self.task_output_formats) > 0:
            if task_filter is not None:
                if task_filter not in self.task_output_formats:
                    raise ValueError(
                        f"PromptTemplate.render_instructions: task_filter={task_filter!r} "
                        f"not found in task_output_formats. "
                        f"Available: {list(self.task_output_formats.keys())}."
                    )
                json_lines: List[str] = [
                    f'  "{task_filter}": {self.task_output_formats[task_filter]}'
                ]
            else:
                json_lines = [
                    f'  "{t.task_name}": {self.task_output_formats[t.task_name]}'
                    for t in self.tasks
                    if t.task_name in self.task_output_formats
                ]
            json_format: str = "{\n" + ",\n".join(json_lines) + "\n}"
            parts.append(f"\n## Output format (follow this EXACTLY):\n{json_format}")

        parts.append(f"\n## Instructions:\n{instr_str}\n")

        return "\n".join(parts)

    @validate
    def render_sample(self, *, sample: DatasetSample) -> str:
        """Format a single sample's input fields using ``input_col_labels``.

        Produces lines of ``{label}: {value}`` for each input column, with
        raw column names mapped to display labels when available.

        Args:
            sample: The dataset sample whose inputs to render.

        Returns:
            Multi-line string with one ``{label}: {value}`` per input column.
        """
        lines: List[str] = []
        for col, val in sample.inputs.items():
            label: str = self.input_col_labels[col]
            lines.append(f"{label}: {val}")
        return "\n".join(lines)

    @validate
    def render_task_prompt(self, *, sample: DatasetSample) -> str:
        """Full prompt sent to the task LLM for one sample.

        Concatenates: instructions + ``## Sample:`` with real data +
        ``## Response:`` marker.  This is the complete, final string; no
        caller assembly is needed.

        Args:
            sample: The dataset sample to include in the prompt.

        Returns:
            Complete prompt string ready for the task LLM.
        """
        sample_text: str = self.render_sample(sample=sample)
        return (
            f"{self.render_instructions()}\n"
            f"## Sample:\n"
            f"{sample_text}\n"
            f"\n## Response:\n"
        )

    def render_for_optimizer(self) -> str:
        """Prompt structure shown to the optimizer LLM in the meta-prompt.

        Identical to ``render_task_prompt`` but with a placeholder instead of
        real sample data.  Shows the optimizer the full structure so it
        understands how its instructions will be used, without exposing actual
        data points (which would cause overfitting).

        Returns:
            Template string with a ``## Sample:`` placeholder.
        """
        return (
            f"{self.render_instructions()}\n"
            f"## Sample:\n"
            f"(input data will be inserted here)\n"
            f"\n## Response:\n"
        )


# Resolve the forward reference now that the template class exists.
OptimizerResult.model_rebuild(_types_namespace={"PromptTemplate": PromptTemplate})
