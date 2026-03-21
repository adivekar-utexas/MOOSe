"""
Full end-to-end pipeline test: runs all 3 algorithms for 6 steps on SummEval.

Tests both single-task (coherence only) and multi-task (all 4 tasks) modes.
After each run, reads the output parquet files and validates the full data
structure at steps 0, 2, and 5.

Requires OPENROUTER_API_KEY in .env.
"""
import json
import os
import shutil
import sys
import time

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "expt"))

from tests.conftest import skip_no_api_key

STEPS = 6
BATCH_SIZE = 4
LOSS_BATCH_SIZE = 2
GRADIENT_BATCH_SIZE = 2
EVAL_EVERY = 99999  # effectively never eval (user requested no validation set)
LLM_FAMILY = "llama3.1"
CHECK_STEPS = [0, 2, 5]
ALGORITHMS = ["opro", "gpo", "textgrad"]


def _run_algorithm(
    *,
    algo_name: str,
    dataset,
    tasks,
    api_key: str,
    output_dir: str,
):
    """Run a single algorithm and return the result dict."""
    from runner import (
        AlgorithmRunner,
        get_initial_prompt,
        get_task_losses,
        create_shared_limits,
        create_task_llm,
        create_optimizer_llm,
        create_gradient_llm,
        create_loss_llm,
    )
    from prompt_moo.algorithm import GPO, OPRO, TextGrad
    from prompt_moo.config import temp_config

    with temp_config(
        task_llm_temperature=0.1,
        optimizer_llm_temperature=0.7,
        gradient_llm_temperature=0.7,
        loss_llm_temperature=0.7,
        substep_delay=0.5,
        verbosity=1,
    ):
        initial_prompt = get_initial_prompt(dataset=dataset, tasks=tasks)
        task_losses = get_task_losses(dataset=dataset, tasks=tasks)
        shared_limits = create_shared_limits()

        task_llm = create_task_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)
        optimizer_llm = create_optimizer_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)
        gradient_llm = create_gradient_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)
        loss_llm = create_loss_llm(llm=LLM_FAMILY, api_key=api_key, limits=shared_limits)

        common_params = {
            "tasks": tasks,
            "steps": STEPS,
            "batch_size": BATCH_SIZE,
            "loss_batch_size": 1 if algo_name == "textgrad" else LOSS_BATCH_SIZE,
            "gradient_batch_size": 1 if algo_name == "textgrad" else GRADIENT_BATCH_SIZE,
            "eval_every": EVAL_EVERY,
            "name": f"e2e_test_{algo_name}",
            "verbosity": 2,
        }

        if algo_name == "gpo":
            algo = GPO(
                task_llm=task_llm,
                gradient_llm=gradient_llm,
                optimizer_llm=optimizer_llm,
                loss_llm=loss_llm,
                task_losses=task_losses,
                k=3,
                warmup_steps=2,
                **common_params,
            )
        elif algo_name == "textgrad":
            algo = TextGrad(
                task_llm=task_llm,
                gradient_llm=gradient_llm,
                optimizer_llm=optimizer_llm,
                loss_llm=loss_llm,
                **common_params,
            )
        elif algo_name == "opro":
            algo = OPRO(
                task_llm=task_llm,
                optimizer_llm=optimizer_llm,
                task_losses=task_losses,
                k=3,
                **common_params,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")

        try:
            results = algo.train(
                dataset=dataset,
                initial_prompt=initial_prompt,
                output_dir=output_dir,
            )
            return results
        finally:
            task_llm.stop()
            optimizer_llm.stop()
            gradient_llm.stop()
            loss_llm.stop()


def _validate_run_logs(
    *,
    output_dir: str,
    algo_name: str,
    task_names: list,
    check_steps: list,
):
    """Read and validate the run_logs parquet files for specific steps."""
    from prompt_moo.observability import ObservabilityManager

    run_logs = ObservabilityManager.read_run_logs(output_dir)
    assert len(run_logs) == STEPS, f"Expected {STEPS} rows, got {len(run_logs)}"

    for step_num in check_steps:
        row = run_logs[run_logs["step"] == step_num]
        assert len(row) == 1, f"Expected 1 row for step {step_num}, got {len(row)}"
        row = row.iloc[0]

        print(f"\n{'='*60}")
        print(f"  {algo_name.upper()} — Step {step_num} — Tasks: {task_names}")
        print(f"{'='*60}")

        # --- batch ---
        batch_data = json.loads(row["batch"]) if isinstance(row["batch"], str) else row["batch"]
        assert "num_samples" in batch_data
        assert batch_data["num_samples"] == BATCH_SIZE
        print(f"  batch: {batch_data['num_samples']} samples")

        # --- predictions ---
        pred_data = json.loads(row["predictions"]) if isinstance(row["predictions"], str) else row["predictions"]
        assert "num_predictions" in pred_data
        assert pred_data["num_predictions"] > 0, "Should have at least 1 prediction"
        first_pred = pred_data["predictions"][0]
        assert "task_outputs" in first_pred
        assert "raw_response" in first_pred
        assert "prompt" in first_pred
        prompt_text = first_pred["prompt"]
        assert "## Instructions:" in prompt_text, (
            f"Task LLM prompt must contain '## Instructions:' section.\n"
            f"Prompt:\n{prompt_text}"
        )
        assert "## Sample" in prompt_text, (
            f"Task LLM prompt must contain '## Sample' section.\n"
            f"Prompt:\n{prompt_text}"
        )
        for tn in task_names:
            assert tn in prompt_text, (
                f"Task name '{tn}' not found in task LLM prompt.\n"
                f"Prompt:\n{prompt_text}"
            )
        print(f"  predictions: {pred_data['num_predictions']} predictions")
        print(f"  task LLM prompt ({len(prompt_text)} chars):")
        print(prompt_text)
        print(f"  first prediction outputs: {first_pred['task_outputs']}")
        print(f"  first raw response: {first_pred['raw_response']}")

        # --- feedbacks ---
        fb_data = json.loads(row["feedbacks"]) if isinstance(row["feedbacks"], str) else row["feedbacks"]
        assert "feedbacks" in fb_data
        feedbacks_dict = fb_data["feedbacks"]
        for tn in task_names:
            if algo_name == "textgrad":
                pass  # TextGrad may not have all tasks in feedbacks if loss_functions missing
            else:
                assert tn in feedbacks_dict, (
                    f"Task '{tn}' missing from feedbacks for {algo_name}. "
                    f"Keys: {list(feedbacks_dict.keys())}"
                )
        print(f"  feedbacks: tasks={list(feedbacks_dict.keys())}")
        for tn, fbs in feedbacks_dict.items():
            print(f"    {tn}: {len(fbs)} feedback(s)")

        # --- gradients ---
        grad_data = json.loads(row["gradients"]) if isinstance(row["gradients"], str) else row["gradients"]
        assert "gradients" in grad_data
        gradients_dict = grad_data["gradients"]
        print(f"  gradients: tasks={list(gradients_dict.keys())}")
        for tn, grads in gradients_dict.items():
            for g in grads:
                print(f"    {tn}: {g.get('gradient_text', '')}")

        # --- prompt_update ---
        pu_data = json.loads(row["prompt_update"]) if isinstance(row["prompt_update"], str) else row["prompt_update"]
        assert "old_instruction" in pu_data
        assert "new_instruction" in pu_data
        assert "meta_prompt" in pu_data
        meta_prompt = pu_data["meta_prompt"]
        assert meta_prompt is not None and len(meta_prompt) > 0
        assert "## Instructions:" in meta_prompt or "instructions" in meta_prompt.lower(), (
            f"Optimizer meta-prompt should reference instructions.\n"
            f"Meta-prompt:\n{meta_prompt}"
        )
        new_instr = pu_data["new_instruction"]
        for tn in task_names:
            assert tn in new_instr, (
                f"Task '{tn}' missing from new_instruction. Keys: {list(new_instr.keys())}"
            )
        print(f"  prompt_update:")
        print(f"    meta_prompt ({len(meta_prompt)} chars):")
        print(meta_prompt)
        print(f"    new instructions:")
        for tn, instr in new_instr.items():
            print(f"      {tn}: {instr}")

        # --- algorithm_context ---
        ctx_data = json.loads(row["algorithm_context"]) if isinstance(row["algorithm_context"], str) else row["algorithm_context"]
        if algo_name in ("opro", "gpo"):
            assert "trajectory" in ctx_data or "loss_functions" in ctx_data
        print(f"  algorithm_context keys: {list(ctx_data.keys())}")

        # --- algorithm_state ---
        state_data = json.loads(row["algorithm_state"]) if isinstance(row["algorithm_state"], str) else row["algorithm_state"]
        print(f"  algorithm_state keys: {list(state_data.keys())}")

    # Validate prompt files exist
    prompts_dir = os.path.join(output_dir, "prompts")
    assert os.path.isdir(prompts_dir)
    for step_num in check_steps:
        for suffix in ["old.txt", "new.txt", "meta_prompt.txt"]:
            fpath = os.path.join(prompts_dir, f"step_{step_num}_{suffix}")
            assert os.path.exists(fpath), f"Missing prompt file: {fpath}"

    # Validate run_summary.json
    summary_path = os.path.join(output_dir, "run_summary.json")
    assert os.path.exists(summary_path)
    with open(summary_path) as f:
        summary = json.load(f)
    assert "completed_at" in summary, "Run should be marked as completed"
    assert summary["total_steps"] == STEPS

    print(f"\n  ✓ All validations passed for {algo_name}")


@skip_no_api_key
class TestFullPipelineE2E:
    """Full end-to-end pipeline test running all 3 algorithms on SummEval."""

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

    @pytest.fixture(scope="class")
    def output_base(self):
        base = os.path.join("tests", "e2e_outputs")
        os.makedirs(base, exist_ok=True)
        yield base

    # ------------------------------------------------------------------
    # Single-task tests (coherence only)
    # ------------------------------------------------------------------
    @pytest.mark.timeout(600)
    @pytest.mark.parametrize("algo_name", ALGORITHMS)
    def test_single_task(self, algo_name, api_key, summeval_dataset, output_base):
        """Run {algo_name} for 6 steps on SummEval coherence (single-task)."""
        coherence_task = [t for t in summeval_dataset.tasks if t.task_name == "coherence"][0]
        tasks = [coherence_task]
        task_names = [t.task_name for t in tasks]

        output_dir = os.path.join(output_base, f"single_{algo_name}")
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)

        print(f"\n{'#'*60}")
        print(f"  RUNNING: {algo_name.upper()} — single-task (coherence)")
        print(f"{'#'*60}")

        results = _run_algorithm(
            algo_name=algo_name,
            dataset=summeval_dataset,
            tasks=tasks,
            api_key=api_key,
            output_dir=output_dir,
        )

        assert results is not None
        assert "output_dir" in results
        assert "final_prompt" in results

        _validate_run_logs(
            output_dir=output_dir,
            algo_name=algo_name,
            task_names=task_names,
            check_steps=CHECK_STEPS,
        )

    # ------------------------------------------------------------------
    # Multi-task tests (all 4 SummEval tasks)
    # ------------------------------------------------------------------
    @pytest.mark.timeout(600)
    @pytest.mark.parametrize("algo_name", ALGORITHMS)
    def test_multi_task(self, algo_name, api_key, summeval_dataset, output_base):
        """Run {algo_name} for 6 steps on SummEval all 4 tasks (multi-task)."""
        tasks = summeval_dataset.tasks
        task_names = [t.task_name for t in tasks]

        output_dir = os.path.join(output_base, f"multi_{algo_name}")
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)

        print(f"\n{'#'*60}")
        print(f"  RUNNING: {algo_name.upper()} — multi-task (all 4)")
        print(f"{'#'*60}")

        results = _run_algorithm(
            algo_name=algo_name,
            dataset=summeval_dataset,
            tasks=tasks,
            api_key=api_key,
            output_dir=output_dir,
        )

        assert results is not None
        assert "output_dir" in results
        assert "final_prompt" in results

        _validate_run_logs(
            output_dir=output_dir,
            algo_name=algo_name,
            task_names=task_names,
            check_steps=CHECK_STEPS,
        )
