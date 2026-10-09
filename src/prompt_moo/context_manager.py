import json
import os
from typing import Any, ClassVar, Dict, Optional

import pandas as pd

from morphic import Registry, Typed, normalize


class SingleRunContext(Typed, Registry):
    """
    Full execution context for a single algorithm run.

    A context is created from the run's output directory (the
    ``output_dir`` returned by ``PromptAlgorithm.train``) plus the
    dataset configuration used to interpret that run's artifacts, using
    Morphic's registry factory.  The registry key selects the
    algorithm-specific subclass and all artifact paths are derived
    automatically::

        ctx = SingleRunContext.of(
            "GPO",                        # → GPOSingleRunContext
            run_dir=output_dir,
            dataset_config=cfg,
        )

    Algorithm-specific subclasses (``GPOSingleRunContext``,
    ``OPROSingleRunContext``, ``TextGradSingleRunContext``,
    ``EmoPromptSingleRunContext``) live in their respective algorithm
    modules and add their algorithm-specific artifact directories.

    Attributes:
        algo_name: Name of the algorithm that produced the run.
            Auto-derived from the resolved class (``context_algo_name``);
            pass explicitly only for custom names.
        run_dir: Absolute path to the run's output directory.
        dataset_config: Dataset configuration for interpreting artifacts.
        prompts_dir: Deprecated prompt-logging directory.
        logs_path: Directory of per-step ``run_logs/step_NNNN*.parquet`` files.
        summary_path: Path to ``run_summary.json``.
        steps_jsonl_path: Path to the append-only ``steps_summary.jsonl`` index.
        agents_md_path: Path to the generated ``AGENTS.md`` run guide.
    """

    _allow_subclass_override: ClassVar[bool] = True

    #: Algorithm name baked into an algorithm-specific subclass (e.g. "GPO").
    #: ``pre_initialize`` uses it to default ``algo_name``, so the
    #: registry-resolved subclass never depends on ``run_summary.json``.
    context_algo_name: ClassVar[Optional[str]] = None

    algo_name: str

    run_dir: str

    dataset_config: Dict[str, Any]

    prompts_dir: str
    logs_path: str
    summary_path: str
    steps_jsonl_path: str
    agents_md_path: str

    @classmethod
    def pre_initialize(cls, data: dict) -> None:
        """Derive every run path and default ``algo_name`` from ``run_dir``.

        Morphic calls ``pre_initialize`` per MRO class (base → derived)
        before pydantic validation, so a full context is created from
        just the run directory plus its algorithm name::

            ctx = SingleRunContext.of(
                "GPO",                        # registry key → subclass
                run_dir=output_dir,           # returned by train()
                dataset_config=cfg,
            )

        The registry-resolved subclass knows its algorithm name
        (``context_algo_name``), so ``algo_name`` only needs to be
        passed explicitly for custom names.  Explicit values for any
        field are always kept (``setdefault``).

        Raises:
            ValueError: If the run's ``run_summary.json`` records a
                different algorithm name than the initialized one.
        """
        run_dir = os.path.abspath(data["run_dir"])
        data["run_dir"] = run_dir

        data.setdefault("algo_name", cls.context_algo_name or "unknown")
        data.setdefault("prompts_dir", os.path.join(run_dir, "prompts"))
        data.setdefault("logs_path", os.path.join(run_dir, "run_logs"))
        data.setdefault(
            "summary_path", os.path.join(run_dir, "run_summary.json")
        )
        data.setdefault(
            "steps_jsonl_path", os.path.join(run_dir, "steps_summary.jsonl")
        )
        data.setdefault("agents_md_path", os.path.join(run_dir, "AGENTS.md"))

        # Consistency check against the run's own summary, when present.
        algo_name = data["algo_name"]
        summary_path = data["summary_path"]
        if algo_name == "unknown" or not os.path.exists(summary_path):
            return

        try:
            with open(summary_path, "r") as f:
                summary = json.load(f)
            summary_config = summary.get("config") or {}
            summary_algo_name = (
                summary_config.get("algo_name")
                or summary_config.get("algorithm")
            )
        except (OSError, ValueError):
            # Unreadable summary; nothing to compare against.
            return

        if summary_algo_name and (
            normalize(algo_name) != normalize(summary_algo_name)
        ):
            raise ValueError(
                f"algo_name mismatch: initialized with {algo_name!r} but "
                f"the run summary at {summary_path!r} records "
                f"{summary_algo_name!r}."
            )

    # ---------------------------------------------------------
    # Filesystem checks
    # ---------------------------------------------------------
    def has_prompts(self) -> bool:
        return os.path.isdir(self.prompts_dir)

    def has_logs(self) -> bool:
        if os.path.isdir(self.logs_path):
            return len(os.listdir(self.logs_path)) > 0
        legacy_path = self.logs_path + ".parquet"
        return os.path.exists(legacy_path)

    def has_summary(self) -> bool:
        return os.path.exists(self.summary_path)

    # ---------------------------------------------------------
    # Artifact loading
    # ---------------------------------------------------------
    def eval_step_path(self, step: int) -> str:
        """Absolute path of the run-level ``eval_step_<step>.parquet``.

        Legacy step-based evaluation only. Training no longer writes these;
        new explicit evaluations use :meth:`eval_prompt_path`.
        """
        return os.path.join(self.run_dir, f"eval_step_{step}.parquet")

    def eval_prompt_path(self, prompt_id: int) -> str:
        """Path of explicit saved-prompt evaluation evidence."""
        return os.path.join(self.run_dir, "evals", f"eval_prompt_id_{prompt_id}.parquet")

    def load_eval_prompt_data(self, prompt_id: int) -> Optional[pd.DataFrame]:
        return self._load_parquet_or_report(self.eval_prompt_path(prompt_id))

    def step_log_path(self, step: int) -> str:
        """Absolute path of ``run_logs/step_NNNN.parquet`` (NNNN = step
        zero-padded to 4 digits).

        Written by GPO, OPRO and TextGrad (one row per optimization
        step).  EmoPrompt writes the same file with one row per
        generated child; see
        :meth:`EmoPromptSingleRunContext.load_child_data`.
        """
        return os.path.join(self.logs_path, f"step_{step:04d}.parquet")

    def _load_parquet_or_report(self, path: str) -> Optional[pd.DataFrame]:
        """Load a parquet file, or report to the user when it is missing.

        Returns ``None`` (after printing ``File does not exist: <path>``)
        instead of raising so exploratory notebooks can keep iterating
        over steps.
        """
        if not os.path.exists(path):
            print(f"File does not exist: {path}")
            return None
        return pd.read_parquet(path)

    def load_eval_step_data(self, step: int) -> Optional[pd.DataFrame]:
        """Load the run-level ``eval_step_<step>.parquet`` evaluation data.

        The returned DataFrame has one row per evaluated sample (columns
        include ``step``, ``sample_id``, per-task predictions and ground
        truths).  Returns ``None`` (with a printed message) when the file
        does not exist.
        """
        return self._load_parquet_or_report(self.eval_step_path(step))

    def load_step_data(self, step: int) -> Optional[pd.DataFrame]:
        """Load ``run_logs/step_NNNN.parquet`` for one optimization step.

        Returns the step's single-row ledger (batch, algorithm state,
        gradients, optimization context, ...), or ``None`` (with a printed
        message) when the file does not exist.
        """
        return self._load_parquet_or_report(self.step_log_path(step))

    # ---------------------------------------------------------
    # Run Status
    # ---------------------------------------------------------
    def load_summary(self) -> Optional[Dict[str, Any]]:
        if self.has_summary():
            with open(self.summary_path, "r") as f:
                return json.load(f)

        print(f"No run_summary.json found in {self.run_dir}.")
        return None

    def status(self) -> str:
        summary = self.load_summary()

        if summary and summary.get("completed_at"):
            return "completed"

        if self.has_logs():
            return "running"

        if self.has_prompts():
            return "initialized"

        return "not_started"
