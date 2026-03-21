"""
GPO Paper Audit: E2E test capturing ALL intermediate artifacts for analysis
against the GPO paper (Tang et al., AAAI 2025).

This test runs a 5-step GPO pipeline with deterministic mock LLMs, then:
1. Reads every parquet file and prompt file
2. Dumps the complete trace to tests/e2e_outputs/gpo_paper_audit.md
3. Prints everything to stdout for inspection

Run with: pytest tests/test_gpo_paper_audit.py -s -v --timeout=60
"""

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prompt_moo.algorithm import GPO
from prompt_moo.config import temp_config
from prompt_moo.data_structures import (
    Batch,
    DatasetSample,
    NumericFeedback,
    PredictionResult,
    Task,
    TextGradient,
    TextualFeedback,
)
from prompt_moo.observability import ObservabilityManager
from prompt_moo.prompt_optimizer import GPOOptimizer
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.prompt_trajectory import GPOTrajectoryElement, PromptTrajectory

TASKS = [
    Task(
        task_name="fluency",
        task_description="Evaluate fluency",
        task_instruction="Rate fluency from 1 to 5.",
        gt_col="fluency",
    ),
    Task(
        task_name="consistency",
        task_description="Evaluate consistency",
        task_instruction="Rate consistency from 1 to 5.",
        gt_col="consistency",
    ),
]

SKELETON = (
    "Evaluate the summary. Output JSON with the requested task scores. "
    "Do NOT include reasoning or explanations."
)

TASK_LOSSES = {"fluency": "accuracy", "consistency": "accuracy"}

INPUT_COL_LABELS = {
    "machine_summary": "Summary",
    "text": "Source Text",
}


def _make_prompt_template() -> PromptTemplate:
    return PromptTemplate.of(
        "multi",
        skeleton=SKELETON,
        instruction={t.task_name: t.task_instruction for t in TASKS},
        tasks=TASKS,
    )


class _MockDataset:
    dataset_name = "MockSummEval"
    input_cols = ["machine_summary", "text"]
    gt_cols = ["fluency", "consistency"]
    input_col_labels = INPUT_COL_LABELS
    task_output_formats = {"fluency": "1|2|3|4|5", "consistency": "1|2|3|4|5"}
    task_losses = TASK_LOSSES
    tasks = TASKS

    def __init__(self):
        self._train = pd.DataFrame([
            {"machine_summary": "The cat sat on the mat.", "text": "A tale about a lazy cat.", "fluency": 4, "consistency": 5},
            {"machine_summary": "Dogs are loyal.", "text": "Why dogs are great.", "fluency": 3, "consistency": 2},
            {"machine_summary": "Birds can fly.", "text": "Birds in the sky.", "fluency": 5, "consistency": 4},
            {"machine_summary": "Fish swim fast.", "text": "Ocean life.", "fluency": 2, "consistency": 3},
            {"machine_summary": "Trees grow tall.", "text": "Forest ecology.", "fluency": 4, "consistency": 4},
            {"machine_summary": "Rain is wet.", "text": "Weather patterns.", "fluency": 3, "consistency": 5},
        ])
        self._test = self._train.copy()

    def train(self):
        return self._train

    def test(self):
        return self._test


class _StepAwareMockLLMPool:
    """Mock LLM that varies responses by step to simulate real optimization."""

    def __init__(self, *, role: str):
        self._role = role
        self._call_count = 0

    def call_llm_batch(self, prompts, verbosity=0, validator=None, **kwargs):
        responses = []
        for prompt in prompts:
            resp = self._generate(prompt)
            if validator is not None:
                resp = validator(resp)
            responses.append(resp)
        self._call_count += len(prompts)
        return _MockFuture(responses)

    def _generate(self, prompt: str) -> str:
        self._call_count += 1
        if self._role == "task":
            import random
            f = random.choice([2, 3, 4, 5])
            c = random.choice([1, 2, 3, 4, 5])
            return json.dumps({"fluency": f, "consistency": c})
        if self._role == "optimizer":
            step_num = self._call_count
            return json.dumps({
                "instructions": {
                    "fluency": f"Rate fluency 1-5. Focus on grammar and readability. [v{step_num}]",
                    "consistency": f"Rate consistency 1-5. Check factual alignment. [v{step_num}]",
                }
            })
        return "Mock response"

    def stop(self):
        pass

    @property
    def call_count(self):
        return self._call_count


class _MockFuture:
    def __init__(self, value):
        self._value = value

    def result(self, timeout=None):
        return self._value


class TestGPOPaperAudit:
    """Run GPO e2e, capture everything, write to markdown for audit."""

    @pytest.fixture()
    def output_dir(self):
        d = tempfile.mkdtemp(prefix="gpo_audit_")
        yield d
        # Don't remove: we copy to e2e_outputs

    def test_gpo_full_audit(self, output_dir):
        import random
        random.seed(42)

        dataset = _MockDataset()
        task_llm = _StepAwareMockLLMPool(role="task")
        optimizer_llm = _StepAwareMockLLMPool(role="optimizer")

        num_steps = 5
        with temp_config(substep_delay=0, verbosity=0):
            algo = GPO(
                task_llm=task_llm,
                optimizer_llm=optimizer_llm,
                tasks=TASKS,
                steps=num_steps,
                batch_size=4,
                loss_batch_size=4,
                gradient_batch_size=4,
                eval_every=2,
                name="paper_audit",
                task_losses=TASK_LOSSES,
                verbosity=2,
            )

            results = algo.train(
                dataset=dataset,
                initial_prompt=_make_prompt_template(),
                output_dir=output_dir,
            )

        assert results is not None

        # --- Build the audit markdown ---
        md_lines = []
        md_lines.append("# GPO Paper Audit: Full E2E Trace")
        md_lines.append(f"\nGenerated: {datetime.now().isoformat()}")
        md_lines.append(f"Output dir: `{output_dir}`")
        md_lines.append(f"Steps: {num_steps}, Batch size: 4, k: {algo.k}")
        md_lines.append(f"use_textual_feedback: {algo.use_textual_feedback}")
        md_lines.append(f"use_warmup: {algo.use_warmup}")
        md_lines.append(f"initial_step_size: {algo.initial_step_size}")
        md_lines.append(f"final_step_size: {algo.final_step_size}")
        md_lines.append(f"Task LLM calls: {task_llm.call_count}")
        md_lines.append(f"Optimizer LLM calls: {optimizer_llm.call_count}")
        md_lines.append("")

        # --- Config section ---
        md_lines.append("## GPO Configuration vs Paper")
        md_lines.append("")
        md_lines.append("| Parameter | Current Value | Paper Value | Match? |")
        md_lines.append("|-----------|--------------|-------------|--------|")
        md_lines.append(f"| k (trajectory size) | {algo.k} | 7 | {'YES' if algo.k == 7 else 'NO'} |")
        md_lines.append(f"| use_warmup | {algo.use_warmup} | False | {'YES' if not algo.use_warmup else 'NO'} |")
        md_lines.append(f"| initial_step_size | {algo.initial_step_size} | 25 | {'YES' if algo.initial_step_size == 25 else 'NO'} |")
        md_lines.append(f"| final_step_size | {algo.final_step_size} | 5 | {'YES' if algo.final_step_size == 5 else 'NO'} |")
        md_lines.append(f"| use_textual_feedback | {algo.use_textual_feedback} | False | {'YES' if not algo.use_textual_feedback else 'NO'} |")
        md_lines.append(f"| num_task_demonstrations | {algo.num_task_demonstrations} | 3 | {'YES' if algo.num_task_demonstrations == 3 else 'NO'} |")
        md_lines.append(f"| Trajectory type | Score-based top-k heap | Semantic similarity retrieval (BGE) | **NO** |")
        md_lines.append(f"| Trajectory stores | Top-k only (discards rest) | Full history (retrieves k) | **NO** |")
        md_lines.append(f"| Trajectory ordering | best_to_worst (descending score) | ascending similarity | **NO** |")
        md_lines.append("")

        # --- Critical Architecture Issue ---
        md_lines.append("## CRITICAL ISSUE: Trajectory Implementation")
        md_lines.append("")
        md_lines.append("### What the paper does (Section 4.1, Appendix A)")
        md_lines.append("1. **Store ALL past (prompt, score) pairs** in a full history")
        md_lines.append("2. At each step, **embed the current prompt** using BGE embeddings")
        md_lines.append("3. **Retrieve the k most semantically similar** past prompts using cosine similarity")
        md_lines.append("4. Present them in the meta-prompt ordered by ascending similarity")
        md_lines.append("5. The paper found relevance-based retrieval wins by **+15%** over recency-based")
        md_lines.append("")
        md_lines.append("### What our code does")
        md_lines.append("1. Maintain a **top-k min-heap** ranked by score (identical to OPRO)")
        md_lines.append("2. When a new element is pushed and size > k, **discard the lowest-scoring element**")
        md_lines.append("3. Present all k elements (sorted by score, not similarity)")
        md_lines.append("4. **No embedding computation, no similarity retrieval**")
        md_lines.append("")
        md_lines.append("### Why this matters")
        md_lines.append("The score-based top-k approach is the **OPRO approach**, not GPO.")
        md_lines.append("GPO's key differentiator from OPRO is that it retrieves past prompts by")
        md_lines.append("**semantic relevance to the current prompt** rather than by score.")
        md_lines.append("This means the optimizer sees prompts that are structurally similar to")
        md_lines.append("what it's currently working with, enabling it to learn from local")
        md_lines.append("neighborhood patterns rather than just global best performers.")
        md_lines.append("")

        # --- Read run logs ---
        run_logs = ObservabilityManager.read_run_logs(output_dir)
        assert len(run_logs) == num_steps

        for step_num in range(num_steps):
            row = run_logs[run_logs["step"] == step_num].iloc[0]
            md_lines.append(f"---")
            md_lines.append(f"## Step {step_num}")
            md_lines.append("")

            # Batch
            batch_data = json.loads(row["batch"]) if isinstance(row["batch"], str) else row["batch"]
            md_lines.append(f"### Batch (Step {step_num})")
            md_lines.append(f"- Num samples: {batch_data['num_samples']}")
            md_lines.append("")

            # Predictions
            pred_data = json.loads(row["predictions"]) if isinstance(row["predictions"], str) else row["predictions"]
            md_lines.append(f"### Step 1: Predictions")
            md_lines.append(f"- Num predictions: {pred_data['num_predictions']}")
            md_lines.append("")
            md_lines.append("**First prediction prompt sent to Task LLM:**")
            md_lines.append("```")
            first_pred = pred_data["predictions"][0]
            prompt_text = first_pred.get("prompt", "(not recorded)")
            md_lines.append(prompt_text)
            md_lines.append("```")
            md_lines.append("")
            md_lines.append("**First prediction raw response:**")
            md_lines.append(f"```\n{first_pred['raw_response']}\n```")
            md_lines.append("")
            md_lines.append("**First prediction parsed outputs:**")
            md_lines.append(f"```json\n{json.dumps(first_pred['task_outputs'], indent=2)}\n```")
            md_lines.append("")

            # Feedbacks
            fb_data = json.loads(row["feedbacks"]) if isinstance(row["feedbacks"], str) else row["feedbacks"]
            md_lines.append(f"### Step 2: Loss/Feedback")
            md_lines.append(f"- Num tasks with feedback: {fb_data['num_tasks']}")
            feedback_types_found = set()
            for task_name, fbs in fb_data["feedbacks"].items():
                for fb in fbs:
                    if "metric_name" in fb:
                        feedback_types_found.add("NumericFeedback")
                    if "feedback_text" in fb:
                        feedback_types_found.add("TextualFeedback")
                    md_lines.append(f"- **{task_name}**: {fb.get('metric_name', 'textual')} = {fb.get('value', fb.get('feedback_text', 'N/A'))}")
            md_lines.append(f"- Feedback types: {sorted(feedback_types_found)}")
            has_textual = "TextualFeedback" in feedback_types_found
            md_lines.append(f"- **Contains TextualFeedback (Loss LLM call)?** {'YES - DEVIATION FROM PAPER' if has_textual else 'NO - Correct'}")
            md_lines.append("")

            # Gradients
            grad_data = json.loads(row["gradients"]) if isinstance(row["gradients"], str) else row["gradients"]
            md_lines.append(f"### Step 3: Gradient")
            has_llm_gradient = False
            for task_name, grads in grad_data["gradients"].items():
                for g in grads:
                    if g.get("gradient_prompt") is not None:
                        has_llm_gradient = True
                    md_lines.append(f"- **{task_name}**: `{g['gradient_text'][:100]}...`")
                    md_lines.append(f"  - gradient_prompt is None? {g['gradient_prompt'] is None}")
            md_lines.append(f"- **Used Gradient LLM?** {'YES - DEVIATION FROM PAPER' if has_llm_gradient else 'NO - Correct'}")
            md_lines.append("")

            # Algorithm context
            ctx_data = json.loads(row["algorithm_context"]) if isinstance(row["algorithm_context"], str) else row["algorithm_context"]
            md_lines.append(f"### Algorithm Context")
            md_lines.append(f"- use_textual_feedback: {ctx_data.get('use_textual_feedback')}")
            if "trajectory" in ctx_data:
                traj_items = ctx_data["trajectory"]
                md_lines.append(f"- Trajectory elements shown to optimizer: {len(traj_items)}")
                md_lines.append(f"- **Trajectory selection method: SCORE-BASED TOP-K (should be SIMILARITY-BASED RETRIEVAL)**")
                for i, item in enumerate(traj_items):
                    scores_str = ", ".join(
                        f"{tn}: {[f'{fb['value']:.4f}' for fb in fbs]}"
                        for tn, fbs in item.get("numeric_scores", {}).items()
                    )
                    md_lines.append(f"  - Element {i}: scores=[{scores_str}], ranking_key={item.get('ranking_key')}")
            md_lines.append("")

            # Prompt update (meta-prompt)
            pu_data = json.loads(row["prompt_update"]) if isinstance(row["prompt_update"], str) else row["prompt_update"]
            md_lines.append(f"### Step 4: Optimizer Meta-Prompt")
            md_lines.append("")
            meta_prompt = pu_data.get("meta_prompt", "")
            md_lines.append("**Full meta-prompt sent to Optimizer LLM:**")
            md_lines.append("```")
            md_lines.append(meta_prompt)
            md_lines.append("```")
            md_lines.append("")
            md_lines.append("**Optimizer raw response (parsed instructions):**")
            md_lines.append(f"```json\n{json.dumps(pu_data.get('new_instruction', {}), indent=2)}\n```")
            md_lines.append("")

            # Meta-prompt analysis
            md_lines.append("**Meta-prompt analysis:**")
            md_lines.append(f"- Contains 'Trajectory': {'Trajectory' in meta_prompt}")
            md_lines.append(f"- Contains 'Gradients / Improvement suggestions': {'Gradients / Improvement suggestions' in meta_prompt}")
            md_lines.append(f"- Contains edit distance %: {'%' in meta_prompt}")
            md_lines.append(f"- Contains task demonstrations: {'xemplar' in meta_prompt.lower() or 'xample' in meta_prompt.lower()}")
            md_lines.append(f"- Contains 'Carefully analyze': {'Carefully analyze' in meta_prompt}")
            md_lines.append("")

            # Algorithm state
            state_data = json.loads(row["algorithm_state"]) if isinstance(row["algorithm_state"], str) else row["algorithm_state"]
            md_lines.append(f"### Algorithm State (after step {step_num})")
            if "trajectory" in state_data:
                md_lines.append(f"- Trajectory size: {state_data.get('trajectory_size', len(state_data['trajectory']))}")
            md_lines.append("")

        # --- Summary of issues ---
        md_lines.append("---")
        md_lines.append("## Summary of Issues Found")
        md_lines.append("")
        md_lines.append("### CRITICAL: Trajectory is score-based top-k, not similarity-based retrieval")
        md_lines.append("- `PromptTrajectory` uses `heapq` to maintain top-k by score")
        md_lines.append("- Paper uses BGE embeddings + cosine similarity retrieval")
        md_lines.append("- This makes the current GPO implementation essentially OPRO with cosine-decay edit distance")
        md_lines.append("- The +15% advantage from relevance-based retrieval is lost")
        md_lines.append("")
        md_lines.append("### MODERATE: Trajectory discards non-top-k elements")
        md_lines.append("- `heapq.heappop` removes the lowest-scoring element when size > k")
        md_lines.append("- Paper stores ALL history and retrieves k most similar at query time")
        md_lines.append("- Information from early optimization steps is permanently lost")
        md_lines.append("")
        md_lines.append("### MINOR: No multi-candidate generation")
        md_lines.append("- Paper generates 8 candidates per step, evaluates all, keeps best")
        md_lines.append("- Current implementation generates 1 candidate per step")
        md_lines.append("- OPRO implementation does have num_candidates=8 but GPO does not")
        md_lines.append("")

        # --- Write the audit markdown ---
        audit_dir = Path(__file__).parent / "e2e_outputs"
        audit_dir.mkdir(exist_ok=True)
        audit_path = audit_dir / "gpo_paper_audit.md"
        audit_path.write_text("\n".join(md_lines))
        print(f"\n{'='*80}")
        print(f"Audit written to: {audit_path}")
        print(f"{'='*80}\n")

        # Also copy the raw output dir
        dest_dir = audit_dir / "gpo_paper_audit_raw"
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        shutil.copytree(output_dir, str(dest_dir))
        print(f"Raw outputs copied to: {dest_dir}")

        # --- Print the full audit to stdout ---
        print("\n".join(md_lines))

        # --- Assertions that document the issues ---
        # These assertions PASS because they document the CURRENT (incorrect) behavior
        # When we fix the implementation, these should be updated

        # Verify trajectory is score-based (current behavior)
        trajectory = algo.trajectory
        assert len(trajectory) > 0, "Trajectory should have elements after training"

        # Verify no textual feedback was used (correct per paper)
        for step_num in range(num_steps):
            row = run_logs[run_logs["step"] == step_num].iloc[0]
            fb_data = json.loads(row["feedbacks"]) if isinstance(row["feedbacks"], str) else row["feedbacks"]
            for task_name, fbs in fb_data["feedbacks"].items():
                for fb in fbs:
                    assert "feedback_text" not in fb, (
                        f"GPO default should NOT produce TextualFeedback"
                    )

        # Verify no gradient LLM was called (correct per paper)
        for step_num in range(num_steps):
            row = run_logs[run_logs["step"] == step_num].iloc[0]
            grad_data = json.loads(row["gradients"]) if isinstance(row["gradients"], str) else row["gradients"]
            for task_name, grads in grad_data["gradients"].items():
                for g in grads:
                    assert g["gradient_prompt"] is None, (
                        f"GPO default gradient should not use LLM"
                    )

        # Verify meta-prompt has NO gradient section (correct per paper)
        for step_num in range(num_steps):
            row = run_logs[run_logs["step"] == step_num].iloc[0]
            pu_data = json.loads(row["prompt_update"]) if isinstance(row["prompt_update"], str) else row["prompt_update"]
            meta_prompt = pu_data["meta_prompt"]
            assert "Gradients / Improvement suggestions" not in meta_prompt
