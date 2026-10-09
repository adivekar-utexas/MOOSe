"""Explicit saved-prompt evaluation, independent of optimizer state."""
import json
import os
from urllib.parse import urlsplit

import pandas as pd

from .data_structures import Batch, DatasetSample
from .metrics import Metric
from .prompt_template import PromptTemplate
from .runtime_config import DatasetConfig, LLMConfig
from .task_predictor import TaskPredictor


def safe_model_config(config):
    """Persist only typed settings and environment-variable names, never keys."""
    if not isinstance(config, dict):
        return None
    allowed = set(LLMConfig.model_fields)
    result = {k: v for k, v in config.items() if k in allowed}
    if result.get("api_base"):
        url = urlsplit(result["api_base"])
        if url.username or url.password or url.query or url.fragment:
            raise ValueError("Model api_base must not contain credentials or query parameters")
    return LLMConfig(**result).model_dump(mode="json")


def reconstruction_settings(dataset, tasks, task_llm, predictor):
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
                        "task_model": safe_model_config(vars(task_llm).get("_promptmoo_model_config")) if task_llm is not None else None,
                        "task_predictor": predictor, "dataset_override_required": True,
                        "model_override_required": task_llm is None or not vars(task_llm).get("_promptmoo_model_config")}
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
                               seed=dataset.seed, val_fraction=0).model_dump(mode="json")
    config["data_dir"] = os.path.abspath(config["data_dir"])
    config["path"] = {k: os.path.abspath(v) for k, v in config["path"].items()}
    model = safe_model_config(vars(task_llm).get("_promptmoo_model_config")) if task_llm is not None else None
    return {"dataset": config, "tasks": [t.model_dump(mode="json") for t in tasks],
            "task_model": model, "task_predictor": predictor,
            "model_override_required": model is None}


def evaluate_saved_prompt(run_dir, prompt_id, metrics=("accuracy",), *, split="test",
                          dataset=None, task_llm=None, model_config=None, batch_size=None,
                          verbosity=1):
    """Evaluate one saved ID; reconstruct dataset/model or accept explicit overrides.

    Returns predictions, metric values/directions and the parquet path. Pools built
    here are stopped here; caller-owned pools are never stopped. Missing/invalid
    predictions are excluded from metric pairs and retained in the evidence file.
    """
    if isinstance(prompt_id, bool) or not isinstance(prompt_id, int) or prompt_id < 0:
        raise ValueError("prompt_id must be a non-negative integer")
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(metrics, str) or not metrics:
        raise ValueError("metrics must be a nonempty sequence of metric names")
    metric_classes = [(name, Metric.get_subclass(name)) for name in metrics]
    with open(os.path.join(run_dir, "run_summary.json"), encoding="utf-8") as stream:
        settings = json.load(stream)["config"]["evaluation_settings"]
    prompt = PromptTemplate.load_artifact(os.path.join(run_dir, "prompts", f"prompt_id_{prompt_id}.json"))
    if dataset is None:
        if settings.get("dataset") is None:
            raise ValueError("Run has no reconstructable dataset; supply dataset")
        dataset = DatasetConfig(**settings["dataset"]).build()
    if set(dataset.input_cols) != set(prompt.input_col_labels):
        raise ValueError("Saved prompt inputs differ from evaluation dataset")
    data = getattr(dataset, split)()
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
        predictions = TaskPredictor.of(settings["task_predictor"]["name"]).predict(
            Batch(step=0, samples=samples), prompt, task_llm, verbosity=verbosity,
            input_col_labels=prompt.input_col_labels,
            task_output_specs=dataset.task_output_specs,
            task_output_mappings=prompt.task_output_mappings)
    finally:
        if owned:
            task_llm.stop()
    by_id = {p.sample_id: p for p in predictions}
    rows = []
    for sample in samples:
        pred = by_id.get(sample.sample_id)
        rows.append({"prompt_id": prompt_id, "split": split, "sample_id": sample.sample_id,
                     "prompt": pred.prompt if pred else prompt.render_task_prompt(sample=sample),
                     "inputs": sample.inputs, "raw_response": pred.raw_response if pred else None,
                     "parser_error": pred.parser_error if pred else "Missing prediction",
                     **{f"gt_{k}": v for k, v in sample.ground_truths.items()},
                     **{f"pred_{t.task_name}": pred.task_outputs.get(t.task_name) if pred else None for t in prompt.tasks}})
    frame = pd.DataFrame(rows)
    scores = {}
    for task in prompt.tasks:
        pairs = frame[[f"gt_{task.task_name}", f"pred_{task.task_name}"]].dropna()
        scores[task.task_name] = {}
        spec = dataset.task_output_specs.get(task.task_name)
        for name, cls in metric_classes:
            value = cls.compute(y_true=pairs.iloc[:, 0].tolist(), y_pred=pairs.iloc[:, 1].tolist(),
                                num_classes=spec.num_classes if spec else 0) if len(pairs) else None
            scores[task.task_name][name] = {"value": value, "direction": cls.optimization_direction,
                                           "valid_pairs": len(pairs)}
            frame[f"{task.task_name}_{name}"] = value
            if verbosity:
                display = cls(value=value).display_score if value is not None else "N/A"
                print(f"{task.task_name}: {name}={display} ({cls.optimization_direction})")
    path = os.path.join(run_dir, "evals", f"eval_prompt_id_{prompt_id}.parquet")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_parquet(path, engine="pyarrow", index=False)
    return {"prompt_id": prompt_id, "split": split, "metrics": scores,
            "predictions": frame, "path": path}
