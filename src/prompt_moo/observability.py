"""
Observability Manager: Comprehensive logging for prompt optimization runs.

This module handles all logging, file storage, and output generation for research analysis.
"""

import json
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd

from .data_structures import Batch, PredictionResult
from .prompt_template_utils import PromptTemplate


class ObservabilityManager:
    """Manages all logging and output for optimization runs.

    Attributes:
        output_dir: Directory for storing all output files
        parquet_path: Path to Parquet file with step-by-step logs
        summary_path: Path to summary JSON file
        prompts_dir: Directory for storing prompt text files
        run_data: List of step data dictionaries
        current_step_data: Current step's data being accumulated
    """

    def __init__(self, output_dir: str):
        """Initialize observability manager.

        Args:
            output_dir: Directory to store all outputs
        """
        self.output_dir = output_dir
        self.parquet_path = os.path.join(output_dir, "run_logs.parquet")
        self.summary_path = os.path.join(output_dir, "run_summary.json")
        self.prompts_dir = os.path.join(output_dir, "prompts")

        # Create directories
        os.makedirs(self.prompts_dir, exist_ok=True)

        self.run_data: List[Dict[str, Any]] = []
        self.current_step_data: Dict[str, Any] = {}

    def log_config(self, config: Dict[str, Any]):
        """Log run configuration.

        Args:
            config: Configuration dictionary with all hyperparameters
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(self.summary_path, "w") as f:
            json.dump(
                {
                    "run_id": run_id,
                    "started_at": datetime.now().isoformat(),
                    "config": config,
                },
                f,
                indent=2,
            )

    def log_step_start(self, step: int):
        """Log the start of a step.

        Args:
            step: Step number
        """
        self.current_step_data = {"step": step, "timestamp": datetime.now().isoformat()}

    def log_batch(self, batch: Batch):
        """Log the batch samples.

        Args:
            batch: Batch of dataset samples
        """
        self.current_step_data["batch"] = {
            "step": batch.step,
            "num_samples": len(batch.samples),
            "samples": [s.model_dump() for s in batch.samples],
        }

    def log_predictions(self, predictions: List[PredictionResult]):
        """Log prediction results.

        Args:
            predictions: List of prediction results
        """
        self.current_step_data["predictions"] = {
            "num_predictions": len(predictions),
            "predictions": [p.model_dump() for p in predictions],
        }

    def log_feedbacks(self, feedbacks: Dict):
        """Log feedback/loss computations.

        Args:
            feedbacks: Dict of feedbacks from loss computer (keys are Task objects)
        """
        serialized_feedbacks = {}
        for task, feedback_list in feedbacks.items():
            serialized_feedbacks[task.task_name] = [
                fb.model_dump() for fb in feedback_list
            ]

        self.current_step_data["feedbacks"] = {
            "num_tasks": len(feedbacks),
            "feedbacks": serialized_feedbacks,
        }

    def log_gradients(self, gradients: Dict):
        """Log gradient computations including LLM prompts and responses.

        Args:
            gradients: Dict of gradients from gradient computer (keys are Task objects)
        """
        serialized_gradients = {}
        for task, gradient_list in gradients.items():
            serialized_gradients[task.task_name] = [
                g.model_dump() for g in gradient_list
            ]

        self.current_step_data["gradients"] = {
            "num_tasks": len(gradients),
            "gradients": serialized_gradients,
        }

    def log_algorithm_context(self, context: Dict[str, Any]):
        """Log algorithm-specific context passed to components.

        Args:
            context: Algorithm context dict (e.g., loss_functions, trajectory, etc.)
        """
        # Serialize trajectory if present
        serialized_context = {}
        for key, value in context.items():
            if key == "trajectory" and value is not None:
                # Serialize trajectory as list of elements
                try:
                    serialized_context["trajectory"] = [
                        {
                            "loss_fns": elem.loss_fns,
                            "scores": elem.scores,
                            "grads": elem.grads,
                            "instructions": elem.instructions,
                            "ranking_metric": elem.ranking_metric(),
                        }
                        for elem in value.get_topk()
                    ]
                    serialized_context["trajectory_k"] = value.k
                except Exception:
                    serialized_context["trajectory"] = str(value)
            elif key == "batch":
                # Skip batch - already logged separately
                continue
            else:
                serialized_context[key] = value

        self.current_step_data["algorithm_context"] = serialized_context

    def log_algorithm_state(self, state: Dict[str, Any]):
        """Log algorithm-specific state after updates.

        Args:
            state: Algorithm state dict (e.g., trajectory, previous_instructions, etc.)
        """
        # Similar serialization as context
        serialized_state = {}
        for key, value in state.items():
            if key == "trajectory" and value is not None:
                try:
                    serialized_state["trajectory"] = [
                        {
                            "loss_fns": elem.loss_fns,
                            "scores": elem.scores,
                            "grads": elem.grads,
                            "instructions": elem.instructions,
                            "ranking_metric": elem.ranking_metric(),
                        }
                        for elem in value.get_topk()
                    ]
                    serialized_state["trajectory_k"] = value.k
                    serialized_state["trajectory_size"] = len(value)
                except Exception:
                    serialized_state["trajectory"] = str(value)
            else:
                serialized_state[key] = value

        self.current_step_data["algorithm_state"] = serialized_state

    def log_prompt_update(
        self,
        old_prompt: PromptTemplate,
        new_prompt: PromptTemplate,
        meta_prompt: str = None,
        optimizer_response: str = None,
    ):
        """Log prompt update with full text storage including optimizer LLM calls.

        Args:
            old_prompt: Previous prompt template
            new_prompt: New prompt template
            meta_prompt: The meta-prompt sent to optimizer LLM
            optimizer_response: The raw response from optimizer LLM
        """
        step = self.current_step_data["step"]

        # Save full prompts to files
        old_prompt_path = os.path.join(self.prompts_dir, f"step_{step}_old.txt")
        new_prompt_path = os.path.join(self.prompts_dir, f"step_{step}_new.txt")

        with open(old_prompt_path, "w") as f:
            f.write(old_prompt.to_str())
        with open(new_prompt_path, "w") as f:
            f.write(new_prompt.to_str())

        # Also save meta-prompt and optimizer response for full observability
        if meta_prompt is not None:
            meta_prompt_path = os.path.join(
                self.prompts_dir, f"step_{step}_meta_prompt.txt"
            )
            with open(meta_prompt_path, "w") as f:
                f.write(meta_prompt)

        if optimizer_response is not None:
            optimizer_response_path = os.path.join(
                self.prompts_dir, f"step_{step}_optimizer_response.txt"
            )
            with open(optimizer_response_path, "w") as f:
                f.write(optimizer_response)

        self.current_step_data["prompt_update"] = {
            "old_prompt_file": f"prompts/step_{step}_old.txt",
            "new_prompt_file": f"prompts/step_{step}_new.txt",
            "old_instruction": getattr(old_prompt, "instruction", {}),
            "new_instruction": getattr(new_prompt, "instruction", {}),
            "instructions_changed": getattr(new_prompt, "instruction", {}),
            "meta_prompt": meta_prompt,
            "optimizer_response": optimizer_response,
            "meta_prompt_file": f"prompts/step_{step}_meta_prompt.txt"
            if meta_prompt is not None
            else None,
            "optimizer_response_file": f"prompts/step_{step}_optimizer_response.txt"
            if optimizer_response is not None
            else None,
        }

    def log_evaluation(self, step: int, results: Dict[str, Any]):
        """Log evaluation results.

        Args:
            step: Step number
            results: Evaluation results dictionary
        """
        prompt = results.get("task_prompt", "")
        preds = results.get("prompt_predictions", [])
        inputs = results.get("dataset_inputs", [])

        pred_map = {p.sample_id: p for p in preds}
        input_map = {s.sample_id: s for s in inputs}

        ## Flatten rows
        flattened = []
        for sid, sample in input_map.items():
            pred_obj = pred_map.get(sid)
            pred_outputs = pred_obj.task_outputs if pred_obj else {}

            # Flatten ground_truths into separate columns
            ground_truths = getattr(sample, "ground_truths", {})
            ground_truth_flat = {f"gt_{k}": v for k, v in ground_truths.items()}

            # Flatten predicted outputs if they are dict-like (e.g., {"taskA": "...", "taskB": "..."})
            pred_flat = {f"pred_{k}": v for k, v in pred_outputs.items()}

            raw_response = getattr(pred_obj, "raw_response", None) if pred_obj else None

            row = {
                "step": step,
                "sample_id": sid,
                "task_prompt": prompt,
                "inputs": getattr(sample, "inputs", {}),
                "prediction_score": raw_response,
            }

            # Merge flattened components
            row.update(ground_truth_flat)
            row.update(pred_flat)

            flattened.append(row)

        df = pd.DataFrame(flattened)
        output_path = os.path.join(self.output_dir, f"eval_step_{step}.parquet")
        df.to_parquet(output_path, engine="fastparquet")
        print(f"[Observer] Saved evaluation results → {output_path}")
        self.current_step_data["evaluation"] = {
            "step": step,
            "results_file": output_path,
            # "results_df": df,
        }

    def log_step_end(self, step: int):
        """Finalize and write step data.

        Args:
            step: Step number
        """
        self.run_data.append(self.current_step_data)
        pd.DataFrame(self.run_data).to_parquet(self.parquet_path, engine="fastparquet")
        print(f"[Observer] Saved run logs → {self.parquet_path}")
        self.current_step_data = {}

    def finalize(self):
        """Finalize the run and write summary."""
        # Read existing summary
        with open(self.summary_path, "r") as f:
            summary = json.load(f)

        # Add final data
        summary["completed_at"] = datetime.now().isoformat()
        summary["total_steps"] = len(self.run_data)
        summary["steps_summary"] = [
            {
                "step": step_data.get("step"),
                "timestamp": step_data.get("timestamp"),
                "has_evaluation": "evaluation" in step_data,
            }
            for step_data in self.run_data
        ]

        # Write updated summary
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)
