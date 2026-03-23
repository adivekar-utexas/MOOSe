"""
Focused test: run all 4 valid TextGrad multi-task strategy configs and
dump the LLM prompts at each stage for manual inspection.

Runs 3 steps, batch_size=2, multi-task (all 4 SummEval tasks), for each of:
  1. S/S/S  (loss=separate, gradient=separate, optimizer=separate)
  2. S/S/C  (loss=separate, gradient=separate, optimizer=combine)  [default]
  3. S/C/C  (loss=separate, gradient=combine,  optimizer=combine)
  4. C/C/C  (loss=combine,  gradient=combine,  optimizer=combine)

Usage:
    pytest tests/test_textgrad_modes.py -s -v --timeout=900
"""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "expt"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tests.conftest import skip_no_api_key

STEPS = 3
BATCH_SIZE = 2
EVAL_EVERY = 99999
LLM_FAMILY = os.environ.get("E2E_LLM_FAMILY", "qwen3")

OUTPUT_BASE = Path(__file__).parent / "e2e_outputs" / "textgrad_modes"

VALID_CONFIGS: List[Tuple[str, str, str, str]] = [
    ("SSS", "separate_tasks", "separate_tasks", "separate_tasks"),
    ("SSC", "separate_tasks", "separate_tasks", "combine_all_tasks"),
    ("SCC", "separate_tasks", "combine_all_tasks", "combine_all_tasks"),
    ("CCC", "combine_all_tasks", "combine_all_tasks", "combine_all_tasks"),
]


def _extract_prompts_from_run(*, output_dir: str, num_steps: int) -> str:
    """Read run_logs and extract the LLM prompts at each stage into markdown."""
    from prompt_moo.observability import ObservabilityManager

    run_logs = ObservabilityManager.read_run_logs(output_dir)
    lines: List[str] = []

    for step_num in range(num_steps):
        matching = run_logs[run_logs["step"] == step_num]
        if len(matching) == 0:
            lines.append(f"## Step {step_num} — MISSING")
            continue

        row = matching.iloc[0]
        lines.append(f"## Step {step_num}")
        lines.append("")

        # Task LLM prompts (first prediction only, for brevity)
        if "predictions" in row and row["predictions"] is not None:
            pred_data = json.loads(row["predictions"]) if isinstance(row["predictions"], str) else row["predictions"]
            preds = pred_data.get("predictions", [])
            if len(preds) > 0:
                p = preds[0]
                lines.append("### Task LLM (Step 1: Predict)")
                lines.append("")
                lines.append("**Prompt (sample 0):**")
                lines.append("```")
                lines.append(p.get("prompt", "N/A"))
                lines.append("```")
                lines.append(f"**Raw response:** `{p.get('raw_response', 'N/A')}`")
                lines.append(f"**Parsed:** `{json.dumps(p.get('task_outputs', {}))}`")
                lines.append("")

        # Loss LLM prompts (first feedback per task, for brevity)
        if "feedbacks" in row and row["feedbacks"] is not None:
            fb_data = json.loads(row["feedbacks"]) if isinstance(row["feedbacks"], str) else row["feedbacks"]
            feedbacks_dict = fb_data.get("feedbacks", {})
            lines.append("### Loss LLM (Step 2: Compute Loss)")
            lines.append("")
            for task_name, fbs in feedbacks_dict.items():
                if len(fbs) > 0:
                    fb = fbs[0]
                    if "feedback_prompt" in fb and fb["feedback_prompt"] is not None:
                        lines.append(f"**Task: {task_name} — Loss prompt (sample 0):**")
                        lines.append("```")
                        lines.append(fb["feedback_prompt"])
                        lines.append("```")
                        lines.append(f"**Response:** {fb.get('feedback_text', 'N/A')[:200]}...")
                        lines.append("")

        # Gradient LLM prompts (first gradient per task)
        if "gradients" in row and row["gradients"] is not None:
            grad_data = json.loads(row["gradients"]) if isinstance(row["gradients"], str) else row["gradients"]
            gradients_dict = grad_data.get("gradients", {})
            lines.append("### Gradient LLM (Step 3: Compute Gradient)")
            lines.append("")
            for task_name, grads in gradients_dict.items():
                if len(grads) > 0:
                    g = grads[0]
                    if g.get("gradient_prompt") is not None:
                        lines.append(f"**Task: {task_name} — Gradient prompt (sample 0):**")
                        lines.append("```")
                        lines.append(g["gradient_prompt"])
                        lines.append("```")
                        lines.append(f"**Response:** {g.get('gradient_text', 'N/A')[:200]}...")
                        lines.append("")

        # Optimizer LLM prompt
        if "prompt_update" in row and row["prompt_update"] is not None:
            pu_data = json.loads(row["prompt_update"]) if isinstance(row["prompt_update"], str) else row["prompt_update"]
            meta_prompt = pu_data.get("meta_prompt")
            if meta_prompt is not None:
                lines.append("### Optimizer LLM (Step 4: Optimize Prompt)")
                lines.append("")
                lines.append("**Meta-prompt:**")
                lines.append("```")
                lines.append(meta_prompt)
                lines.append("```")
                lines.append(f"**Response:** `{pu_data.get('optimizer_response', 'N/A')[:300]}...`")
                lines.append("")
                lines.append("**New instructions:**")
                lines.append("```json")
                lines.append(json.dumps(pu_data.get("new_instruction", {}), indent=2))
                lines.append("```")
                lines.append("")

        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def _run_one_config(
    *,
    config_name: str,
    loss_strategy: str,
    gradient_strategy: str,
    optimizer_strategy: str,
    api_key: str,
    dataset: Any,
    tasks: List[Any],
) -> str:
    """Run TextGrad with one config, return path to markdown artifact."""
    from runner import (
        create_gradient_llm,
        create_loss_llm,
        create_optimizer_llm,
        create_shared_limits,
        create_task_llm,
        get_initial_prompt,
    )
    from prompt_moo.algorithm import TextGrad
    from prompt_moo.config import temp_config

    output_dir = str(OUTPUT_BASE / config_name / "run")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    with temp_config(
        task_llm_temperature=0.1,
        optimizer_llm_temperature=0.7,
        gradient_llm_temperature=0.7,
        loss_llm_temperature=0.7,
        substep_delay=1.0,
        verbosity=2,
    ):
        initial_prompt = get_initial_prompt(dataset=dataset, tasks=tasks)
        shared_limits = create_shared_limits()

        task_llm = create_task_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)
        optimizer_llm = create_optimizer_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)
        gradient_llm = create_gradient_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)
        loss_llm = create_loss_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)

        try:
            algo = TextGrad(
                task_llm=task_llm,
                gradient_llm=gradient_llm,
                optimizer_llm=optimizer_llm,
                loss_llm=loss_llm,
                tasks=tasks,
                steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_every=EVAL_EVERY,
                name=f"textgrad_modes_{config_name}",
                verbosity=2,
                loss_task_strategy=loss_strategy,
                gradient_task_strategy=gradient_strategy,
                optimizer_task_strategy=optimizer_strategy,
            )

            algo.train(
                dataset=dataset,
                initial_prompt=initial_prompt,
                output_dir=output_dir,
            )

            report = _extract_prompts_from_run(output_dir=output_dir, num_steps=STEPS)
            header = (
                f"# TextGrad Mode: {config_name}\n\n"
                f"- loss_task_strategy: `{loss_strategy}`\n"
                f"- gradient_task_strategy: `{gradient_strategy}`\n"
                f"- optimizer_task_strategy: `{optimizer_strategy}`\n"
                f"- steps: {STEPS}, batch_size: {BATCH_SIZE}\n"
                f"- tasks: {', '.join(t.task_name for t in tasks)}\n\n"
            )
            md_path = OUTPUT_BASE / config_name / f"textgrad_{config_name}_prompts.md"
            md_path.write_text(header + report)
            print(f"\n  Artifact: {md_path}")
            return str(md_path)

        finally:
            task_llm.stop()
            optimizer_llm.stop()
            gradient_llm.stop()
            loss_llm.stop()


@skip_no_api_key
class TestTextGradModes:
    """Run all 4 valid TextGrad multi-task strategy configs."""

    @pytest.fixture(scope="class")
    def api_key(self):
        key = os.environ.get("OPENROUTER_API_KEY")
        if key is None or len(key) == 0:
            pytest.skip("OPENROUTER_API_KEY not set")
        return key

    @pytest.fixture(scope="class")
    def summeval_dataset(self):
        from dataset import SummEval
        return SummEval(data_dir="expt")

    @pytest.mark.timeout(900)
    @pytest.mark.parametrize(
        "config_name,loss_s,grad_s,opt_s",
        VALID_CONFIGS,
        ids=[c[0] for c in VALID_CONFIGS],
    )
    def test_textgrad_mode(
        self, config_name, loss_s, grad_s, opt_s, api_key, summeval_dataset
    ):
        tasks = summeval_dataset.tasks
        print(f"\n{'#' * 60}")
        print(f"  TextGrad config: {config_name} (L={loss_s}, G={grad_s}, O={opt_s})")
        print(f"{'#' * 60}")

        md_path = _run_one_config(
            config_name=config_name,
            loss_strategy=loss_s,
            gradient_strategy=grad_s,
            optimizer_strategy=opt_s,
            api_key=api_key,
            dataset=summeval_dataset,
            tasks=tasks,
        )

        assert os.path.exists(md_path)
        content = Path(md_path).read_text()
        assert len(content) > 100
        assert "## Step 0" in content
        assert "## Step 1" in content
        assert "## Step 2" in content
        print(f"  PASSED: {config_name}")
