"""
End-to-end test for the GPO algorithm with real LLM calls.

This mirrors the TextGrad end-to-end style: it runs the real GPO training loop
against the SummEval dataset, writes prompt/response artifacts to markdown, and
verifies that the run produced a non-empty report.

Configuration via environment variables:

    E2E_LLM_FAMILY=DeepSeek    LLM family key (default: DeepSeek)

Usage:

    pytest tests/test_e2e_gpo.py -s -v --timeout=900
    E2E_LLM_FAMILY=qwen3 pytest tests/test_e2e_gpo.py -s -v --timeout=900

Requires one of the configured DeepSeek endpoint env vars in .env.
"""

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, List, Tuple

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "expt"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from tests.conftest import skip_no_api_key

STEPS = 12
BATCH_SIZE = 8
EVAL_EVERY = 1
LLM_FAMILY = os.environ.get("E2E_LLM_FAMILY", "DeepSeek")
OUTPUT_BASE = Path(__file__).parent / "e2e_outputs" / "gpo"



def _register_model_pricing(llm_family: str) -> None:
    """Register pricing metadata for the configured LLM family before workers start."""
    import litellm

    from runner import LLM_CONFIGS

    llm_cfg = LLM_CONFIGS[llm_family]
    for key in ["task_model", "loss_model", "gradient_model", "optimizer_model"]:
        model_cfg = llm_cfg[key]
        litellm.register_model(
            {
                model_cfg["name"]: {
                    "input_cost_per_token": model_cfg["input_cost_per_token"],
                    "output_cost_per_token": model_cfg["output_cost_per_token"],
                }
            }
        )


def _extract_prompts_from_run(*, output_dir: str, num_steps: int) -> str:
    """Read run logs and extract the main LLM prompts into a markdown report."""
    from prompt_moo.observability import ObservabilityManager

    run_logs = ObservabilityManager.read_run_logs(output_dir)
    lines: List[str] = []

    for step_num in range(1, num_steps + 1):
        matching = run_logs[run_logs["step"] == step_num]
        if len(matching) == 0:
            lines.append(f"## Step {step_num} — MISSING")
            continue

        row = matching.iloc[0]
        lines.append(f"## Step {step_num}")
        lines.append("")

        if "predictions" in row and row["predictions"] is not None:
            pred_data = (
                json.loads(row["predictions"])
                if isinstance(row["predictions"], str)
                else row["predictions"]
            )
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
                lines.append("")

        if "feedbacks" in row and row["feedbacks"] is not None:
            fb_data = (
                json.loads(row["feedbacks"])
                if isinstance(row["feedbacks"], str)
                else row["feedbacks"]
            )
            feedbacks_dict = fb_data.get("feedbacks", {})
            lines.append("### Loss / Feedback")
            lines.append("")
            for task_name, fbs in feedbacks_dict.items():
                if len(fbs) > 0:
                    fb = fbs[0]
                    lines.append(f"**Task: {task_name}**")
                    lines.append("")
                    lines.append(f"- score: {fb.get('metric', {}).get('value', 'N/A')}")
                    if "feedback_text" in fb:
                        lines.append(f"- feedback_text: {fb.get('feedback_text', 'N/A')}")
                    lines.append("")

        if "meta_prompt" in row and row["meta_prompt"] is not None:
            meta_prompt = row["meta_prompt"]
            lines.append("### Optimizer LLM (Step 4: Optimize Prompt)")
            lines.append("")
            lines.append("**Meta-prompt:**")
            lines.append("```")
            lines.append(meta_prompt)
            lines.append("```")
            lines.append("")

        lines.append("---")
        lines.append("")

    return "\n".join(lines)


def _run_one_config(*, config_name: str, api_key: str, dataset: Any, tasks: List[Any]) -> str:
    """Run GPO and write a markdown artifact containing the main prompts."""
    from runner import create_optimizer_llm, create_task_llm, get_initial_prompt, get_task_losses
    from prompt_moo.algorithm import GPO
    from prompt_moo.config import temp_config

    output_dir = str(OUTPUT_BASE / config_name / "run")
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    _register_model_pricing(LLM_FAMILY)

    with temp_config(substep_delay=1.0, verbosity=2):
        initial_prompt = get_initial_prompt(dataset=dataset, tasks=tasks)
        task_losses = get_task_losses(dataset=dataset, tasks=tasks)

        task_llm = create_task_llm(llm=LLM_FAMILY)
        optimizer_llm = create_optimizer_llm(llm=LLM_FAMILY)

        try:
            algo = GPO(
                task_llm=task_llm,
                optimizer_llm=optimizer_llm,
                task_losses=task_losses,
                tasks=tasks,
                steps=STEPS,
                batch_size=BATCH_SIZE,
                eval_every=EVAL_EVERY,
                name=f"gpo_e2e_{config_name}",
                verbosity=2,
            )

            algo.train(
                dataset=dataset,
                initial_prompt=initial_prompt,
                output_dir=output_dir,
            )

            report = _extract_prompts_from_run(output_dir=output_dir, num_steps=STEPS)
            header = (
                f"# GPO E2E Report: {config_name}\n\n"
                f"- steps: {STEPS}, batch_size: {BATCH_SIZE}\n"
                f"- tasks: {', '.join(t.task_name for t in tasks)}\n\n"
            )
            md_path = OUTPUT_BASE / config_name / f"gpo_{config_name}_prompts.md"
            md_path.write_text(header + report)
            print(f"\n  Artifact: {md_path}")
            return str(md_path)
        finally:
            task_llm.stop()
            optimizer_llm.stop()


class TestGPOE2E:
    """Run the real GPO pipeline and capture prompt artifacts."""

    @pytest.fixture(scope="class")
    def api_key(self):
        from runner import LLM_CONFIGS

        cfg = LLM_CONFIGS.get(LLM_FAMILY)
        if cfg is None:
            raise ValueError(f"Unknown LLM family: {LLM_FAMILY}")

        api_key = None
        for env_name in cfg.get("endpoint_env_vars", []):
            key = os.environ.get(env_name)
            if key:
                api_key = key
                print(f"  Using {env_name} from DeepSeek endpoint env vars")
                break

        if api_key is None or len(api_key) == 0:
            pytest.skip(
                f"No DeepSeek endpoint API key found in {cfg.get('endpoint_env_vars', [])}"
            )
        return api_key

    @pytest.fixture(scope="class")
    def summeval_dataset(self):
        from dataset import SummEval

        return SummEval(data_dir="expt")

    @pytest.mark.timeout(900)
    def test_gpo_real_run(self, api_key, summeval_dataset):
        tasks = summeval_dataset.tasks
        print(f"\n{'#' * 60}")
        print("  GPO real end-to-end run")
        print(f"{'#' * 60}")

        md_path = _run_one_config(
            config_name="default",
            api_key=api_key,
            dataset=summeval_dataset,
            tasks=tasks,
        )

        assert os.path.exists(md_path)
        content = Path(md_path).read_text()
        assert len(content) > 100
        assert "## Step 1" in content
        assert "## Step 2" in content
        print("  PASSED: GPO")
