"""
E2E TextGrad test that captures all intermediate artifacts to disk.

Runs TextGrad for 2 steps on a tiny SummEval subset (batch_size=2, 2 tasks)
with real LLM calls.  Writes every prompt, raw response, and parsed output
from each of the 4 pipeline steps into a structured markdown file for
manual analysis against the TextGrad paper specification.

Requires OPENROUTER_API_KEY in .env.
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "expt"))

from tests.conftest import skip_no_api_key

from prompt_moo.config import promptmoo_config, temp_config
from prompt_moo.data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from prompt_moo.loss_computer import TextGradLossComputer
from prompt_moo.gradient_computer import TextGradGradientComputer
from prompt_moo.prompt_optimizer import TextGradOptimizer
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.task_predictor import StandardTaskPredictor, parse_task_response


TASKS = [
    Task(
        task_name="fluency",
        task_description="Evaluate the fluency and readability of the summary",
        task_instruction="Rate fluency on a scale from 1 (very poor) to 5 (excellent). Consider grammar, flow, and readability.",
        gt_col="fluency",
    ),
    Task(
        task_name="consistency",
        task_description="Evaluate whether the summary is factually consistent with the source text",
        task_instruction="Rate consistency on a scale from 1 (inconsistent) to 5 (fully consistent). Check for factual alignment with source.",
        gt_col="consistency",
    ),
]

INPUT_COL_LABELS = {
    "machine_summary": "Summary",
    "text": "Source Text",
}

SKELETON = (
    "Evaluate the summary. Output JSON with the requested task scores. "
    "Do NOT include reasoning or explanations. "
    "Each task score should contain a single integer.\n"
    "Output the following task scores: fluency, consistency.\n"
    'Output format (follow this EXACTLY):\n'
    '{\n  "fluency": <1-5>,\n  "consistency": <1-5>\n}'
)

SAMPLES = [
    DatasetSample(
        sample_id="s0",
        inputs={
            "machine_summary": "The study found that regular exercise reduces heart disease risk by 30 percent.",
            "text": "A major longitudinal study published in the New England Journal of Medicine followed 50,000 participants over 20 years and found that regular moderate exercise reduces the risk of cardiovascular disease by approximately 30 percent.",
        },
        ground_truths={"fluency": 4, "consistency": 5},
    ),
    DatasetSample(
        sample_id="s1",
        inputs={
            "machine_summary": "Scientists say eating vegetables is bad for health and should be avoided.",
            "text": "Nutritional scientists at Harvard published a comprehensive review showing that increased vegetable consumption is strongly associated with reduced risk of chronic diseases including cancer and diabetes.",
        },
        ground_truths={"fluency": 3, "consistency": 1},
    ),
]


def _make_prompt_template() -> PromptTemplate:
    return PromptTemplate.of(
        "multi",
        skeleton=SKELETON,
        instruction={t.task_name: t.task_instruction for t in TASKS},
        tasks=TASKS,
    )


class ArtifactCapture:
    """Captures all prompts, responses, and parsed outputs for analysis."""

    def __init__(self) -> None:
        self.steps: List[Dict[str, Any]] = []
        self._current_step: Dict[str, Any] = {}

    def start_step(self, step: int) -> None:
        self._current_step = {"step": step, "substeps": {}}

    def log(self, substep: str, key: str, value: Any) -> None:
        if substep not in self._current_step["substeps"]:
            self._current_step["substeps"][substep] = {}
        self._current_step["substeps"][substep][key] = value

    def end_step(self) -> None:
        self.steps.append(self._current_step)
        self._current_step = {}

    def to_markdown(self) -> str:
        lines = [
            "# TextGrad E2E Artifact Capture",
            "",
            f"Generated: {datetime.now().isoformat()}",
            "",
            "---",
            "",
        ]

        for step_data in self.steps:
            step_num = step_data["step"]
            lines.append(f"# Step {step_num}")
            lines.append("")

            for substep_name, substep_data in step_data["substeps"].items():
                lines.append(f"## {substep_name}")
                lines.append("")

                for key, value in substep_data.items():
                    lines.append(f"### {key}")
                    lines.append("")
                    if isinstance(value, str):
                        lines.append("```")
                        lines.append(value)
                        lines.append("```")
                    elif isinstance(value, (dict, list)):
                        lines.append("```json")
                        lines.append(json.dumps(value, indent=2, default=str))
                        lines.append("```")
                    else:
                        lines.append(f"`{value}`")
                    lines.append("")

            lines.append("---")
            lines.append("")

        return "\n".join(lines)


@skip_no_api_key
class TestTextGradE2ECapture:
    """Run TextGrad pipeline step-by-step, capturing all artifacts."""

    @pytest.mark.timeout(300)
    def test_textgrad_2_steps_capture_artifacts(self, api_key):
        """Run the full TextGrad pipeline for 2 steps and capture every artifact.

        Steps:
        1. Create all 4 LLM workers with shared limits
        2. For each optimization step:
           a. Step 1 (Predict): format prompts, call task LLM, parse JSON
           b. Step 2 (Loss): build per-instance loss prompts, call loss LLM
           c. Step 3 (Gradient): build per-instance gradient prompts, call gradient LLM
           d. Step 4 (Optimize): build meta-prompt, call optimizer LLM, parse JSON
        3. Write all artifacts to markdown file
        4. Assert structural correctness of each stage's prompts
        """
        from runner import (
            create_shared_limits,
            create_task_llm,
            create_optimizer_llm,
            create_gradient_llm,
            create_loss_llm,
        )
        from prompt_moo.llm_utils import apply_prompt_suffix

        capture = ArtifactCapture()

        with temp_config(
            task_llm_temperature=0.1,
            optimizer_llm_temperature=0.3,
            gradient_llm_temperature=0.3,
            loss_llm_temperature=0.3,
            substep_delay=0.0,
        ):
            limits = create_shared_limits()
            task_llm = create_task_llm(llm="llama3.1", api_key=api_key, limits=limits)
            optimizer_llm = create_optimizer_llm(llm="llama3.1", api_key=api_key, limits=limits)
            gradient_llm = create_gradient_llm(llm="llama3.1", api_key=api_key, limits=limits)
            loss_llm = create_loss_llm(llm="llama3.1", api_key=api_key, limits=limits)

            try:
                current_prompt = _make_prompt_template()
                predictor = StandardTaskPredictor()
                loss_comp = TextGradLossComputer()
                grad_comp = TextGradGradientComputer()
                optimizer = TextGradOptimizer()

                cfg = promptmoo_config.defaults

                for step in range(2):
                    capture.start_step(step)
                    batch = Batch(step=step, samples=SAMPLES)

                    capture.log("0_Config", "current_prompt_to_str", current_prompt.to_str())
                    capture.log("0_Config", "current_instructions", current_prompt.instruction)

                    # ====== STEP 1: PREDICT ======
                    predict_prompts = []
                    for sample in batch.samples:
                        prompt = current_prompt.to_str() + "\n\n"
                        prompt += "## Sample\n"
                        for col, val in sample.inputs.items():
                            label = INPUT_COL_LABELS.get(col, col)
                            prompt += f"{label}: {val}\n"
                        predict_prompts.append(prompt)

                    predict_prompts_sent = apply_prompt_suffix(predict_prompts, task_llm)
                    for i, p in enumerate(predict_prompts_sent):
                        capture.log("1_Predict", f"prompt_sample_{i}", p)

                    raw_responses = task_llm.call_llm_batch(
                        prompts=predict_prompts_sent, verbosity=1,
                    ).result(timeout=cfg.batch_invocation_timeout)

                    predictions = []
                    for sample, prompt, response in zip(batch.samples, predict_prompts_sent, raw_responses):
                        capture.log("1_Predict", f"raw_response_sample_{sample.sample_id}", response)
                        try:
                            outputs = parse_task_response(response)
                            capture.log("1_Predict", f"parsed_output_{sample.sample_id}", outputs)
                            predictions.append(PredictionResult(
                                sample_id=sample.sample_id,
                                task_outputs={k: v for k, v in outputs.items() if isinstance(v, (int, float))},
                                raw_response=response,
                                prompt=prompt,
                            ))
                        except ValueError as e:
                            capture.log("1_Predict", f"parse_error_{sample.sample_id}", str(e))

                    capture.log("1_Predict", "num_successful_predictions", len(predictions))

                    if len(predictions) == 0:
                        capture.log("1_Predict", "ERROR", "No predictions parsed; skipping step")
                        capture.end_step()
                        continue

                    # ====== STEP 2: COMPUTE LOSS ======
                    loss_functions = {t.task_name: {"use_textual": True} for t in TASKS}

                    all_feedbacks: Dict[Task, list] = {}
                    for task in TASKS:
                        task_feedbacks = []
                        for pred, gt in zip(predictions, batch.samples):
                            loss_prompt = TextGradLossComputer._build_textgrad_feedback_prompt(
                                predictions=[pred],
                                ground_truths=[gt],
                                task=task,
                                prompt_template=current_prompt,
                                input_col_labels=INPUT_COL_LABELS,
                            )
                            capture.log("2_Loss", f"prompt_{task.task_name}_{pred.sample_id}", loss_prompt)

                            loss_prompts_sent = apply_prompt_suffix([loss_prompt], loss_llm)
                            loss_responses = loss_llm.call_llm_batch(
                                prompts=loss_prompts_sent, verbosity=1,
                            ).result(timeout=cfg.batch_invocation_timeout)

                            loss_response = loss_responses[0]
                            capture.log("2_Loss", f"response_{task.task_name}_{pred.sample_id}", loss_response)

                            task_feedbacks.append(TextualFeedback(
                                task_name=task.task_name,
                                feedback_text=loss_response,
                                aggregated_from_samples=[pred.sample_id],
                                feedback_prompt=loss_prompt,
                            ))

                        all_feedbacks[task] = task_feedbacks

                    # ====== STEP 3: COMPUTE GRADIENT ======
                    pred_by_sample = {p.sample_id: p for p in predictions}
                    gt_by_sample = {g.sample_id: g for g in batch.samples}

                    all_gradients: Dict[Task, List[TextGradient]] = {}
                    for task in TASKS:
                        task_gradients = []
                        for fb in all_feedbacks[task]:
                            grad_prompt = TextGradGradientComputer._build_textgrad_gradient_prompt(
                                feedbacks=[fb],
                                task=task,
                                prompt_template=current_prompt,
                                pred_by_sample=pred_by_sample,
                                gt_by_sample=gt_by_sample,
                                input_col_labels=INPUT_COL_LABELS,
                            )
                            capture.log("3_Gradient", f"prompt_{task.task_name}_{fb.aggregated_from_samples[0]}", grad_prompt)

                            grad_prompts_sent = apply_prompt_suffix([grad_prompt], gradient_llm)
                            grad_responses = gradient_llm.call_llm_batch(
                                prompts=grad_prompts_sent, verbosity=1,
                            ).result(timeout=cfg.batch_invocation_timeout)

                            grad_response = grad_responses[0]
                            capture.log("3_Gradient", f"response_{task.task_name}_{fb.aggregated_from_samples[0]}", grad_response)

                            task_gradients.append(TextGradient(
                                task_name=task.task_name,
                                gradient_text=grad_response,
                                based_on_feedbacks=fb.aggregated_from_samples,
                                gradient_prompt=grad_prompt,
                            ))

                        all_gradients[task] = task_gradients

                    # ====== STEP 4: OPTIMIZE ======
                    meta_prompt = optimizer.create_meta_prompt(
                        gradients=all_gradients,
                        current_prompt=current_prompt,
                        tasks=TASKS,
                        predictions=predictions,
                        ground_truths=batch.samples,
                        input_col_labels=INPUT_COL_LABELS,
                    )
                    capture.log("4_Optimize", "meta_prompt", meta_prompt)

                    opt_prompts_sent = apply_prompt_suffix([meta_prompt], optimizer_llm)
                    opt_responses = optimizer_llm.call_llm_batch(
                        prompts=opt_prompts_sent, verbosity=1,
                        validator=lambda r: optimizer.parse_meta_prompt_response(response=r, tasks=TASKS),
                    ).result(timeout=cfg.batch_invocation_timeout)

                    opt_response = opt_responses[0]
                    capture.log("4_Optimize", "raw_response", str(opt_response))

                    if isinstance(opt_response, dict):
                        new_instructions = opt_response
                    else:
                        new_instructions = optimizer.parse_meta_prompt_response(
                            response=str(opt_response), tasks=TASKS
                        )
                    capture.log("4_Optimize", "parsed_instructions", new_instructions)

                    updated_tasks = []
                    for task in TASKS:
                        new_instr = new_instructions.get(task.task_name, task.task_instruction)
                        updated_tasks.append(Task(
                            task_name=task.task_name,
                            task_description=task.task_description,
                            task_instruction=new_instr,
                            gt_col=task.gt_col,
                        ))

                    current_prompt = PromptTemplate.of(
                        "multi",
                        skeleton=SKELETON,
                        instruction=new_instructions,
                        tasks=updated_tasks,
                    )
                    capture.log("4_Optimize", "new_prompt_to_str", current_prompt.to_str())

                    capture.end_step()
                    print(f"\n{'='*80}\nStep {step} complete\n{'='*80}\n")

            finally:
                task_llm.stop()
                optimizer_llm.stop()
                gradient_llm.stop()
                loss_llm.stop()

        output_dir = Path(__file__).parent / "e2e_outputs"
        output_dir.mkdir(exist_ok=True)
        output_path = output_dir / "textgrad_e2e_artifacts.md"
        output_path.write_text(capture.to_markdown())
        print(f"\nArtifacts written to: {output_path}")

        # ====== STRUCTURAL ASSERTIONS ======
        for step_data in capture.steps:
            substeps = step_data["substeps"]

            if "2_Loss" in substeps:
                for key, val in substeps["2_Loss"].items():
                    if key.startswith("prompt_"):
                        assert "Model Prediction" in val, f"Loss prompt missing prediction: {key}"
                        assert "Ground Truth" in val, f"Loss prompt missing ground truth: {key}"
                        assert SKELETON not in val, (
                            f"ISSUE: Loss prompt contains the full prompt skeleton. "
                            f"Paper says evaluator should NOT see the prompt template. Key: {key}"
                        )

            if "3_Gradient" in substeps:
                for key, val in substeps["3_Gradient"].items():
                    if key.startswith("prompt_"):
                        assert "<LM_SYSTEM_PROMPT>" in val, f"Gradient prompt missing <LM_SYSTEM_PROMPT>: {key}"
                        assert "<LM_INPUT>" in val, f"Gradient prompt missing <LM_INPUT>: {key}"
                        assert "<LM_OUTPUT>" in val, f"Gradient prompt missing <LM_OUTPUT>: {key}"
                        assert "<OBJECTIVE_FUNCTION>" in val, f"Gradient prompt missing <OBJECTIVE_FUNCTION>: {key}"
                        assert "<VARIABLE>" in val, f"Gradient prompt missing <VARIABLE>: {key}"
                        assert "DO NOT propose a new version" in val

            if "4_Optimize" in substeps:
                meta = substeps["4_Optimize"].get("meta_prompt", "")
                assert "<VARIABLE>" in meta, "Optimizer meta-prompt missing <VARIABLE>"
                assert "<FEEDBACK>" in meta, "Optimizer meta-prompt missing <FEEDBACK>"
                assert "<CONTEXT>" in meta, "Optimizer meta-prompt missing <CONTEXT>"
                assert "<LM_SYSTEM_PROMPT>" in meta, "Optimizer meta-prompt missing <LM_SYSTEM_PROMPT> in CONTEXT"

        print("\nAll structural assertions passed.")
