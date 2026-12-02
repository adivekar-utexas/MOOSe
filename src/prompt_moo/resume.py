"""Locate the restart point of an interrupted training run from its saved artifacts.

A run is complete once ``run_summary.json`` records ``completed_at``. Otherwise
the completed steps are read from ``steps_summary.jsonl`` and training restarts
at the first unfinished step (the recorded ``error_step`` for in-loop failures),
using the prompt and algorithm state logged at the end of the previous step.
"""
import json
import os
from typing import Any, Dict, List, Literal, Optional, Tuple, Type

import numpy as np
import pandas as pd
from morphic import Typed

from .exceptions import DirectoryContainsPreviousResultException

RUN_SUMMARY_FILENAME: str = "run_summary.json"


def read_run_summary(output_dir: str) -> Optional[Dict[str, Any]]:
    """The run's ``run_summary.json`` mapping, or None when the directory holds no run."""
    path: str = os.path.join(output_dir, RUN_SUMMARY_FILENAME)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def is_run_complete(summary: Dict[str, Any]) -> bool:
    return summary.get("completed_at") is not None


def completed_steps(output_dir: str, *, path: Optional[str] = None) -> List[int]:
    """Optimization steps whose ``steps_summary.jsonl`` entry was written (error entries excluded)."""
    path = os.path.join(output_dir, "steps_summary.jsonl") if path is None else path
    steps = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if len(line) == 0:
                    continue
                try:
                    entry: Dict[str, Any] = json.loads(line)
                except json.JSONDecodeError:
                    # A killed process can leave a truncated final line.
                    continue
                if entry.get("type") != "error":
                    steps.add(int(entry["step"]))
    return sorted(steps)


def plain(value: Any) -> Any:
    """Convert parquet-loaded numpy containers/scalars into plain Python values."""
    if isinstance(value, np.ndarray):
        return [plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


class ResumePoint(Typed):
    """Where an interrupted run restarts: ``start_step`` and the recorded failure."""

    output_dir: str
    start_step: int
    error_step: Optional[int] = None
    error: Optional[str] = None
    initial_prompt_artifact: Optional[str] = None

    def describe(self) -> str:
        text: str = f"Resuming {self.output_dir} from step {self.start_step}"
        if self.error_step is not None:
            text += f" (previous run failed at step {self.error_step})"
        return text

    def resolve(self, relative_path: str) -> str:
        # Runs recorded on Windows store backslash-separated relative paths.
        return os.path.join(self.output_dir, *relative_path.replace("\\", "/").split("/"))

    def load_prompt(self, relative_path: str):
        from .prompt_template import PromptTemplate

        return PromptTemplate.load_artifact(self.resolve(relative_path))

    def step_record(self, step: int) -> Dict[str, Any]:
        """The single ``run_logs/step_NNNN.parquet`` row of a completed step."""
        path: str = os.path.join(self.output_dir, "run_logs", f"step_{step:04d}.parquet")
        if not os.path.isfile(path):
            raise ValueError(f"Cannot resume {self.output_dir}: step {step} log {path} is missing")
        frame: pd.DataFrame = pd.read_parquet(path, engine="pyarrow")
        if len(frame) != 1:
            raise ValueError(f"Cannot resume {self.output_dir}: {path} must hold exactly one row")
        return frame.iloc[0].to_dict()

    def prompt_after(self, step: int):
        """The prompt carried into ``step + 1``: the accepted update, else the step's old prompt."""
        record: Dict[str, Any] = self.step_record(step)
        key: str = "new_prompt_artifact" if bool(record["prompt_accepted"]) else "old_prompt_artifact"
        return self.load_prompt(record[key])

    def prompt_before(self, step: int, *, default):
        """The prompt optimized at ``step``: the saved initial prompt for step 1."""
        if step > 1:
            return self.prompt_after(step - 1)
        if self.initial_prompt_artifact is not None:
            return self.load_prompt(self.initial_prompt_artifact)
        return default

    def algorithm_state_after(self, step: int) -> Dict[str, Any]:
        value: Any = self.step_record(step)["algorithm_state"]
        return json.loads(value) if isinstance(value, str) else plain(value)


def check_output_dir(output_dir: str, *, resume: bool) -> Literal["fresh", "resume", "complete"]:
    """Classify ``output_dir`` before training without loading datasets or models.

    Raises:
        DirectoryContainsPreviousResultException: ``run_summary.json`` exists and
            ``resume`` is False.
    """
    summary: Optional[Dict[str, Any]] = read_run_summary(output_dir)
    if summary is None:
        return "fresh"
    if not resume:
        raise DirectoryContainsPreviousResultException(
            f"{output_dir} already contains {RUN_SUMMARY_FILENAME} from a previous run; "
            f"resume it with --resume or choose a different run.output_dir."
        )
    return "complete" if is_run_complete(summary) else "resume"


def find_resume_point(output_dir: str, *, algo_name: str) -> Optional[ResumePoint]:
    """The restart point of an interrupted run, or None when ``output_dir`` holds no run.

    Completed JSONL entries determine the restart step even when a
    KeyboardInterrupt left no ``error_step`` in the summary. The interrupted
    step is retried after the last completed step; an empty ledger restarts
    at step 1. Saved candidates from an unfinished step are not checkpoints.

    Raises:
        ValueError: The run is complete, or was produced by a different algorithm.
    """
    summary: Optional[Dict[str, Any]] = read_run_summary(output_dir)
    if summary is None:
        return None
    if is_run_complete(summary):
        raise ValueError(f"{output_dir} holds a completed run; there is nothing to resume.")
    config: Dict[str, Any] = summary.get("config") or {}
    recorded: Optional[str] = config.get("algo_name")
    if recorded is not None and recorded != algo_name:
        raise ValueError(f"Cannot resume {output_dir}: it was produced by {recorded}, not {algo_name}.")
    steps: List[int] = completed_steps(output_dir)
    return ResumePoint(
        output_dir=output_dir,
        start_step=steps[-1] + 1 if len(steps) > 0 else 1,
        error_step=summary.get("error_step"),
        error=summary.get("error"),
        initial_prompt_artifact=config.get("initial_prompt_artifact"),
    )


def trajectory_elements(entries: List[Dict[str, Any]], element_cls: Type[Any]) -> List[Tuple[Any, Optional[int]]]:
    """Rebuild ``(element, push_order)`` pairs from ``PromptTrajectory.to_serializable_list`` entries.

    ``push_order`` is ``None`` for logs written before it was recorded.
    """
    from .data_structures import NumericFeedback
    from .metrics import Metric

    elements: List[Tuple[Any, Optional[int]]] = []
    for entry in entries:
        scores: Dict[str, List[NumericFeedback]] = {
            task_name: [
                NumericFeedback(
                    task_name=feedback["task_name"],
                    metric=Metric.get_subclass(feedback["metric"]["name"])(**feedback["metric"]),
                    aggregated_from_samples=feedback["aggregated_from_samples"],
                )
                for feedback in feedbacks
            ]
            for task_name, feedbacks in entry["numeric_scores"].items()
        }
        elements.append((element_cls(instructions=entry["instructions"], numeric_scores=scores),
                         entry.get("push_order")))
    return elements
