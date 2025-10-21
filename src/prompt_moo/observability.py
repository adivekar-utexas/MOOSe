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
        jsonl_path: Path to JSONL file with step-by-step logs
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
        self.jsonl_path = os.path.join(output_dir, "run_logs.jsonl")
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
            feedbacks: Dict of feedbacks from loss computer
        """
        serialized_feedbacks = {}
        for k, v in feedbacks.items():
            key_str = k if isinstance(k, str) else "|".join(k)
            serialized_feedbacks[key_str] = [fb.model_dump() for fb in v]

        self.current_step_data["feedbacks"] = {
            "num_tasks": len(feedbacks),
            "feedbacks": serialized_feedbacks,
        }

    def log_gradients(self, gradients: Dict):
        """Log gradient computations.

        Args:
            gradients: Dict of gradients from gradient computer
        """
        serialized_gradients = {}
        for k, v in gradients.items():
            key_str = k if isinstance(k, str) else "|".join(k)
            serialized_gradients[key_str] = [g.model_dump() for g in v]

        self.current_step_data["gradients"] = {
            "num_tasks": len(gradients),
            "gradients": serialized_gradients,
        }

    def log_prompt_update(self, old_prompt: PromptTemplate, new_prompt: PromptTemplate):
        """Log prompt update with full text storage.

        Args:
            old_prompt: Previous prompt template
            new_prompt: New prompt template
        """
        step = self.current_step_data["step"]

        # Save full prompts to files
        old_prompt_path = os.path.join(self.prompts_dir, f"step_{step}_old.txt")
        new_prompt_path = os.path.join(self.prompts_dir, f"step_{step}_new.txt")

        with open(old_prompt_path, "w") as f:
            f.write(old_prompt.to_str())
        with open(new_prompt_path, "w") as f:
            f.write(new_prompt.to_str())

        self.current_step_data["prompt_update"] = {
            "old_prompt_file": f"prompts/step_{step}_old.txt",
            "new_prompt_file": f"prompts/step_{step}_new.txt",
            "old_instruction": old_prompt.instruction
            if hasattr(old_prompt, "instruction")
            else {},
            "new_instruction": new_prompt.instruction
            if hasattr(new_prompt, "instruction")
            else {},
            "instructions_changed": new_prompt.instruction
            if hasattr(new_prompt, "instruction")
            else {},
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

        pred_map = {p.sample_id: p for p in preds if hasattr(p, "sample_id")}
        input_map = {s.sample_id: s for s in inputs if hasattr(s, "sample_id")}

        ## Flatten rows
        flattened = []
        for sid, sample in input_map.items():
            pred_obj = pred_map.get(sid)
            pred_output = getattr(pred_obj, "prediction", None)
            pred_score = getattr(pred_obj, "score", None)

            # Flatten ground_truths into separate columns
            ground_truths = getattr(sample, "ground_truths", {})
            ground_truth_flat = {f"gt_{k}": v for k, v in ground_truths.items()}

            # Flatten predicted outputs if they are dict-like (e.g., {"taskA": "...", "taskB": "..."})
            if isinstance(pred_output, dict):
                pred_flat = {f"pred_{k}": v for k, v in pred_output.items()}
            else:
                pred_flat = {"pred_output": pred_output}

            row = {
                "step": step,
                "sample_id": sid,
                "task_prompt": prompt,
                "inputs": getattr(sample, "inputs", {}),
                "prediction_score": pred_score,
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
        # Write step to JSONL
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(self.current_step_data) + "\n")

        self.run_data.append(self.current_step_data)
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
