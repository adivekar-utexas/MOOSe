import importlib
import json
import os
from typing import Any, ClassVar, Dict, Optional, Tuple, Type

import pandas as pd

from morphic import Registry, Typed


class SingleRunContext(Typed, Registry):
    """
    Full execution context for a single algorithm run.

    A context is initialized from the path of the run's output directory
    (the ``output_dir`` produced by ``PromptAlgorithm.train``) plus the
    dataset configuration used to interpret that run's artifacts.

    Algorithm-specific subclasses (``GPOSingleRunContext``,
    ``OPROSingleRunContext``, ``TextGradSingleRunContext``,
    ``EmoPromptSingleRunContext``) live in their respective algorithm
    modules and add their algorithm-specific artifact directories.

    Attributes:
        algo_name: Name of the algorithm that produced the run.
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
    #: ``produce`` prefers this over inspecting ``run_summary.json`` so that
    #: subclasses never depend on the summary file existing.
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
    # @validate omitted: return type "SingleRunContext" is a forward reference
    # that Pydantic's validate_call cannot resolve at class-definition time.
    def produce(
        cls,
        *,
        run_dir: str,
        dataset_config: Dict[str, Any],
        algo_name: Optional[str] = None,
    ) -> "SingleRunContext":
        """Build a run context from the run's output directory path.

        Algorithm-specific subclasses set ``context_algo_name``, so calling
        e.g. ``EmoPromptSingleRunContext.produce(run_dir=...,
        dataset_config=...)`` yields the EmoPrompt context without touching
        the summary file.  The base class falls back to reading
        ``run_summary.json`` (``algo_name="unknown"`` when absent).
        """
        run_directory = os.path.abspath(run_dir)

        summary_path = os.path.join(run_directory, "run_summary.json")

        if algo_name is None:
            algo_name = cls.context_algo_name
        if algo_name is None:
            algo_name = _read_algo_name_from_summary(summary_path) or "unknown"

        return cls.of(
            algo_name=algo_name,
            run_dir=run_directory,
            dataset_config=dataset_config,
            prompts_dir=os.path.join(run_directory, "prompts"),
            logs_path=os.path.join(run_directory, "run_logs"),
            summary_path=summary_path,
            steps_jsonl_path=os.path.join(run_directory, "steps_summary.jsonl"),
            agents_md_path=os.path.join(run_directory, "AGENTS.md"),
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

        Every algorithm writes one of these at evaluation steps (plus a
        baseline ``eval_step_0.parquet``) directly under ``run_dir``.
        """
        return os.path.join(self.run_dir, f"eval_step_{step}.parquet")

    def step_log_path(self, step: int) -> str:
        """Absolute path of ``run_logs/step_NNNN.parquet`` (NNNN = step
        zero-padded to 4 digits).

        Written by GPO, OPRO and TextGrad (one row per optimization
        step).  EmoPrompt instead writes one ``step_NNNN_child_I.parquet``
        per generated child; see :meth:`EmoPromptSingleRunContext.child_log_path`.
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


# Small dispatch table for algorithm-specific context classes.  Modules are
# imported lazily (algorithm modules import ``..data_structures``, which
# imports this module) and only when a matching run is discovered.
_CONTEXT_CLASS_BY_ALGO: Dict[str, Tuple[str, str]] = {
    "gpo": ("prompt_moo.algorithm.gpo", "GPOSingleRunContext"),
    "opro": ("prompt_moo.algorithm.opro", "OPROSingleRunContext"),
    "textgrad": ("prompt_moo.algorithm.textgrad", "TextGradSingleRunContext"),
    "emoprompt": ("prompt_moo.algorithm.emoprompt", "EmoPromptSingleRunContext"),
    "emo_prompt": ("prompt_moo.algorithm.emoprompt", "EmoPromptSingleRunContext"),
}


def _read_algo_name_from_summary(summary_path: str) -> Optional[str]:
    """Return the algorithm name recorded in ``run_summary.json`` if present."""
    if not os.path.exists(summary_path):
        return None

    with open(summary_path, "r") as f:
        summary = json.load(f)

        if "config" not in summary:
            raise ValueError(
                f"Run summary at {summary_path} is missing 'config' key. "
                f"Available keys: {list(summary.keys())}."
            )
        summary_config = summary["config"]

        if (
            "algo_name" not in summary_config
            and "algorithm" not in summary_config
        ):
            raise ValueError(
                f"Run summary config at {summary_path} is missing both 'algo_name' "
                f"and 'algorithm' keys. Available keys: {list(summary_config.keys())}."
            )
        return (
            summary_config.get("algo_name")
            or summary_config.get("algorithm")
            or None
        )


def _context_class_for_algo(algo_name: str) -> Type["SingleRunContext"]:
    """Resolve the run-context class for an algorithm name (lazy import)."""
    module_name, class_name = _CONTEXT_CLASS_BY_ALGO.get(
        algo_name.lower(), (None, None)
    )
    if module_name is None:
        return SingleRunContext

    module = importlib.import_module(module_name)
    context_cls = getattr(module, class_name)
    if not issubclass(context_cls, SingleRunContext):
        raise TypeError(
            f"Resolved {class_name} from {module_name} is not a "
            f"SingleRunContext subclass."
        )
    return context_cls


def build_run_contexts(
    *,
    expt_dir: str,
    dataset_configuration: Dict[str, Any],
) -> Dict[str, SingleRunContext]:
    """Build a run context for every run directory under ``expt_dir``.

    Replacement for the removed ``ExptRunContext.build``.  Each run's
    ``algo_name`` (read from its ``run_summary.json``) selects the
    algorithm-specific context class.  Returned dict keys are the run's
    algorithm name, disambiguated with the run-directory basename when the
    same algorithm appears more than once.
    """
    expt_dir = os.path.abspath(expt_dir)

    runs: Dict[str, SingleRunContext] = {}
    if os.path.isdir(expt_dir):
        for item in sorted(os.listdir(expt_dir)):
            run_dir = os.path.join(expt_dir, item)
            if not os.path.isdir(run_dir):
                continue

            summary_path = os.path.join(run_dir, "run_summary.json")
            algo_name = _read_algo_name_from_summary(summary_path) or "unknown"
            context_cls = _context_class_for_algo(algo_name)
            ctx = context_cls.produce(
                run_dir=run_dir,
                dataset_config=dataset_configuration,
            )

            key = ctx.algo_name
            if key in runs:
                key = f"{ctx.algo_name}_{os.path.basename(run_dir)}"
            runs[key] = ctx
    else:
        print(f"{expt_dir} - Not found!")

    return runs
