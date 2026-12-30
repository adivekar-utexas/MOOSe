import json
import os
from importlib import import_module
from typing import Any, ClassVar, Dict, Optional
from urllib.parse import urlsplit

import pandas as pd
from morphic import Registry, Typed, normalize

#: Training-time predictions of each saved prompt on the run's validation set (the
#: prompt-ranking rows): ``evals/val/val_prompt_<id>.parquet``.
VAL_EVIDENCE_DIR = os.path.join("evals", "val")


def val_evidence_path(run_dir: str, prompt_id: str) -> str:
    """Path of one prompt's training-time predictions on the validation set."""
    from .prompt_artifacts import validate_prompt_id

    validate_prompt_id(prompt_id)
    return os.path.join(run_dir, VAL_EVIDENCE_DIR, f"val_prompt_{prompt_id}.parquet")


def prediction_evidence(*, prompt_id: str, split: str, samples, predictions, prompt) -> pd.DataFrame:
    """One row per sample: inputs, rendered prompt, raw LLM response, parser error, ground truths
    (``gt_<task>``) and parsed predictions (``pred_<task>``); no metric columns."""
    by_id = {p.sample_id: p for p in predictions}
    rows = []
    for sample in samples:
        pred = by_id.get(sample.sample_id)
        rows.append({"prompt_id": prompt_id, "split": split, "sample_id": sample.sample_id,
                     "prompt": pred.prompt if pred else prompt.render_task_prompt(sample=sample),
                     "inputs": sample.inputs, "raw_response": pred.raw_response if pred else None,
                     "parser_error": pred.parser_error if pred else "Missing prediction",
                     **{f"gt_{k}": v for k, v in sample.ground_truths.items()},
                     **{f"pred_{t.task_name}": pred.task_outputs.get(t.task_name) if pred else None
                        for t in prompt.tasks}})
    return pd.DataFrame(rows)


def score_evidence(frame: pd.DataFrame, *, tasks, metrics, dataset, verbosity: int = 0) -> Dict[str, Dict[str, Any]]:
    """Metric values per task from an evidence frame's ``gt_<task>`` / ``pred_<task>`` columns.

    Rows without a prediction are excluded; a task with no valid pair scores None.
    """
    from .metrics import Metric

    scores: Dict[str, Dict[str, Any]] = {}
    for task in tasks:
        pairs = frame[[f"gt_{task.task_name}", f"pred_{task.task_name}"]].dropna()
        scores[task.task_name] = {}
        spec = dataset.task_output_specs.get(task.task_name)
        for name in metrics:
            cls = Metric.get_subclass(name)
            value = cls.compute(y_true=pairs.iloc[:, 0].tolist(), y_pred=pairs.iloc[:, 1].tolist(),
                                num_classes=spec.num_classes if spec else 0) if len(pairs) else None
            scores[task.task_name][name] = {"value": value, "direction": cls.optimization_direction,
                                           "valid_pairs": len(pairs)}
            if verbosity:
                display = cls(value=value).display_score if value is not None else "N/A"
                print(f"{task.task_name}: {name}={display} ({cls.optimization_direction})")
    return scores


class SingleRunContext(Typed, Registry):
    """
    Full execution context for a single algorithm run.

    Create a context with ``SingleRunContext.of("<algo_name>", run_dir=output_dir)`` and call
    ``evaluate_prompt(prompt_id, metrics)`` to evaluate a saved prompt.
    Algorithm and dataset metadata are inferred from the run summary when
    available. Morphic's registry factory optionally selects an
    algorithm-specific subclass; all artifact paths are derived automatically::

        ctx = SingleRunContext.of(
            "GPO",                        # Ã¢â€ â€™ GPOSingleRunContext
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
    def of(cls, registry_key: Optional[str] = None, /, **data: Any) -> "SingleRunContext":
        """Resolve a run context, registering built-in contexts for named lookups."""
        if registry_key is not None:
            import_module(".algorithm", __package__)
        return super().of(registry_key, **data)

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

        summary_path = data.get("summary_path", os.path.join(run_dir, "run_summary.json"))
        if os.path.exists(summary_path):
            try:
                with open(summary_path, encoding="utf-8") as stream:
                    config = json.load(stream).get("config") or {}
                data.setdefault("dataset_config", config.get("evaluation_settings", {}).get("dataset") or {})
                data.setdefault("algo_name", cls.context_algo_name or config.get("algo_name") or config.get("algorithm") or "unknown")
            except (OSError, ValueError):
                pass
        data.setdefault("dataset_config", {})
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

    def eval_prompt_path(self, prompt_id: str, *, split: str = "test") -> str:
        """Path of explicit saved-prompt evaluation evidence for one split.

        Test evidence keeps its historical name; other splits carry a suffix, so
        validation selection and test reporting never overwrite each other.
        """
        from .prompt_artifacts import validate_prompt_id
        validate_prompt_id(prompt_id)
        suffix: str = "" if split == "test" else f"_split_{split}"
        return os.path.join(self.run_dir, "evals", f"eval_prompt_id_{prompt_id}{suffix}.parquet")

    def load_eval_prompt_data(self, prompt_id: str, *, split: str = "test") -> Optional[pd.DataFrame]:
        return self._load_parquet_or_report(self.eval_prompt_path(prompt_id, split=split))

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

    def evaluate_prompt(self, prompt_id: str, metrics=("accuracy",), *, split="test",
                        dataset=None, task_llm=None, model_config=None, batch_size=None,
                        verbosity=1, evaluation_data=None, print_metrics=True):
        """Evaluate one saved ID; reconstruct dataset/model or accept explicit overrides.

        evaluation_data optionally supplies an already sampled frame shared across IDs.
        print_metrics=False suppresses score lines without changing prediction verbosity.
        model_config replaces the saved task model; its predictor is then derived from
        that model instead of the saved one, so standard and decision models can swap.

        Returns predictions, metric values/directions and the parquet path. Pools built
        here are stopped here; caller-owned pools are never stopped. Missing/invalid
        predictions are excluded from metric pairs and retained in the evidence file.
        """
        from .data_structures import Batch, DatasetSample
        from .metrics import Metric
        from .prompt_template import PromptTemplate
        from .runtime_config import DatasetConfig, LLMConfig
        from .task_predictor import (
            TaskPredictor,
            check_task_predictor_matches_model,
            resolve_task_predictor_name,
        )

        run_dir = self.run_dir
        from .prompt_artifacts import prompt_artifact_path, validate_prompt_id
        validate_prompt_id(prompt_id)
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be positive")
        if isinstance(metrics, str) or not metrics:
            raise ValueError("metrics must be a nonempty sequence of metric names")
        for name in metrics:
            Metric.get_subclass(name)
        with open(os.path.join(run_dir, "run_summary.json"), encoding="utf-8") as stream:
            settings = json.load(stream)["config"]["evaluation_settings"]
        prompt = PromptTemplate.load_artifact(str(prompt_artifact_path(run_dir, prompt_id)))
        if dataset is None:
            if settings.get("dataset") is None:
                raise ValueError("Run has no reconstructable dataset; supply dataset")
            dataset = DatasetConfig(**settings["dataset"]).build()
        if set(dataset.input_cols) != set(prompt.input_col_labels):
            raise ValueError("Saved prompt inputs differ from evaluation dataset")
        data = getattr(dataset, split)() if evaluation_data is None else evaluation_data
        if batch_size is not None:
            data = data.head(batch_size)
        if data.empty:
            raise ValueError("Evaluation split is empty")
        samples = [DatasetSample(sample_id=str(i), inputs={c: row[c] for c in dataset.input_cols},
                                 ground_truths={t.task_name: row[t.gt_col] for t in prompt.tasks})
                   for i, row in data.reset_index(drop=True).iterrows()]
        owned = task_llm is None
        if owned:
            config = model_config or settings.get("task_model")
            if config is None:
                raise ValueError("Run has no reconstructable model; supply task_llm or model_config")
            task_llm = LLMConfig(**config).build()
        try:
            if owned and model_config is not None:
                predictor_name = resolve_task_predictor_name(task_llm=task_llm)
            else:
                # The saved name is kept, but must still match the model actually used.
                predictor_name = settings["task_predictor"]["name"]
                check_task_predictor_matches_model(task_predictor_name=predictor_name, task_llm=task_llm)
            predictions = TaskPredictor.of(predictor_name).predict(
                Batch(step=0, samples=samples), prompt, task_llm, verbosity=verbosity,
                input_col_labels=prompt.input_col_labels,
                task_output_specs=dataset.task_output_specs,
                task_output_mappings=prompt.task_output_mappings)
        finally:
            if owned:
                task_llm.stop()
        frame = prediction_evidence(prompt_id=prompt_id, split=split, samples=samples,
                                    predictions=predictions, prompt=prompt)
        scores = score_evidence(frame, tasks=prompt.tasks, metrics=metrics, dataset=dataset,
                                verbosity=verbosity if print_metrics else 0)
        for task, by_metric in scores.items():
            for name, score in by_metric.items():
                frame[f"{task}_{name}"] = score["value"]
        path = self.eval_prompt_path(prompt_id, split=split)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        frame.to_parquet(path, engine="pyarrow", index=False)
        return {"prompt_id": prompt_id, "split": split, "metrics": scores,
                "predictions": frame, "path": path}


    @staticmethod
    def safe_model_config(config):
        """Persist only typed settings and environment-variable names, never keys."""
        from .runtime_config import LLMConfig

        if not isinstance(config, dict):
            return None
        allowed = set(LLMConfig.model_fields)
        result = {k: v for k, v in config.items() if k in allowed}
        if result.get("api_base"):
            url = urlsplit(result["api_base"])
            if url.username or url.password or url.query or url.fragment:
                raise ValueError("Model api_base must not contain credentials or query parameters")
        return LLMConfig(**result).model_dump(mode="json")


    @staticmethod
    def reconstruction_settings(dataset, tasks, task_llm, predictor):
        from .runtime_config import DatasetConfig

        source = getattr(dataset, "source", None)
        if isinstance(source, DatasetConfig):
            config = source.model_dump(mode="json")
            config["setup"] = {}
            task_fields = {"task_name", "task_description", "task_instruction", "gt_col", "output_spec", "mappings", "loss"}
            config["tasks"] = [{k: v for k, v in entry.items() if k in task_fields}
                               for entry in source.task_entries()]
        else:
            entries = {}
            for task in tasks:
                spec = dataset.task_output_specs.get(task.task_name)
                if spec is None:
                    return {"dataset": None, "tasks": [t.model_dump(mode="json") for t in tasks],
                            "task_model": SingleRunContext.safe_model_config(vars(task_llm).get("_moose_model_config")) if task_llm is not None else None,
                            "task_predictor": predictor, "dataset_override_required": True,
                            "model_override_required": task_llm is None or not vars(task_llm).get("_moose_model_config")}
                params = spec.model_dump(exclude={"format_fn", "output_noun_override"})
                kind = {"OrdinalIntOutputSpec": "ordinal_int", "OrdinalStrOutputSpec": "ordinal_str",
                        "CategoricalOutputSpec": "categorical", "FloatRangeOutputSpec": "float_range"}.get(type(spec).__name__)
                if type(spec).__name__ == "BinaryOutputSpec":
                    kind, params = "categorical", {"labels": [spec.false_label, spec.true_label]}
                entries[task.task_name] = {**task.model_dump(mode="json"), "output_spec": {"type": kind, **params},
                                           "mappings": dataset.task_output_mappings.get(task.task_name, {})}
            config = DatasetConfig(name=dataset.dataset_name, data_dir=dataset.data_dir,
                                   input_cols=dataset.input_cols, tasks=entries,
                                   path={"train": dataset.train_path(), "test": dataset.test_path()},
                                   train_size=dataset.train_size, test_size=dataset.test_size,
                                   seed=dataset.seed,
                                   val_fraction=getattr(dataset, "val_fraction", 0.2),
                                   val_size=getattr(dataset, "val_size", None)).model_dump(mode="json")
        config["data_dir"] = os.path.abspath(config["data_dir"])
        config["path"] = {k: os.path.abspath(v) if v is not None else None for k, v in config["path"].items()}
        model = SingleRunContext.safe_model_config(vars(task_llm).get("_moose_model_config")) if task_llm is not None else None
        return {"dataset": config, "tasks": [t.model_dump(mode="json") for t in tasks],
                "task_model": model, "task_predictor": predictor,
                "model_override_required": model is None}
