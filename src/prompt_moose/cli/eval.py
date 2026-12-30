"""Evaluate saved content-hash prompt IDs using typed configuration."""
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

from pandas.util import hash_pandas_object

from prompt_moose.algorithm.emoprompt import EmoPromptSingleRunContext
from prompt_moose.prompt_artifacts import FINAL_FRONT

from .common import force_task_decisions, load_command_args, split_force_decisions_flag


def _format_metric_value(*, metric_name: str, value):
    """Format a stored score for the table without re-validating the metric.

    Some metrics (``lce``) require fields beyond ``value`` that evaluation does not
    retain, so build the instance without validation: ``display_score`` reads only
    ``value`` and the display settings, which keep their defaults.
    """
    if value is None:
        return "N/A"
    from prompt_moose.metrics import Metric

    return Metric.get_subclass(metric_name).model_construct(value=value).display_score


def _print_evaluation_table(results, metrics):
    headers = ["ID", "Task"]
    for name in metrics:
        headers.extend([name, "Direction"])
    headers.append("FilePath")
    rows = []
    for result in results:
        for task, scores in result["metrics"].items():
            row = [str(result["prompt_id"]), task]
            for name in metrics:
                score = scores[name]
                row.extend([_format_metric_value(metric_name=name, value=score["value"]), score["direction"]])
            row.append(str(result["path"]))
            rows.append(row)
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(text.ljust(width) for text, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(text.ljust(width) for text, width in zip(row, widths)))


CACHE_NAME = "prompts-eval.jsonl"


def _model_config(args):
    """Explicit eval.task_llm (merged over train.task_llm), else None to reuse the run's saved model."""
    task_llm = getattr(args.eval, "task_llm", None)
    return None if task_llm is None else task_llm.model_dump(mode="json")


def _task_value_ranges(dataset_settings):
    """``(min, max)`` label range per task, used to derive a Pareto reference point.

    The dataset YAML keys tasks by task name, while the saved evaluation settings
    serialize them as a list, so both shapes are accepted.
    """
    tasks = dataset_settings.get("tasks") or {}
    entries = list(tasks.items()) if isinstance(tasks, dict) else [(None, task) for task in tasks]
    ranges = {}
    for key, task in entries:
        name = task.get("task_name") or key
        if name is None:
            raise ValueError(
                f"A dataset task has neither a task_name nor a mapping key, so its label range cannot be "
                f"used for the Pareto reference point. Task keys: {list(task)}."
            )
        spec = task.get("output_spec") or {}
        minimum, maximum = spec.get("min_val"), spec.get("max_val")
        if minimum is None or maximum is None:
            # A mapped ordinal task carries its numeric span in mappings instead.
            numeric = [v for v in (task.get("mappings") or {}).values() if isinstance(v, (int, float))]
            if len(numeric) > 0:
                minimum, maximum = min(numeric), max(numeric)
        if minimum is not None and maximum is not None and not float(minimum) < float(maximum):
            raise ValueError(
                f"Task {name!r} has an invalid label range ({minimum}, {maximum}); the Pareto reference "
                f"point needs min_val < max_val."
            )
        ranges[name] = None if minimum is None or maximum is None else (float(minimum), float(maximum))
    return ranges


def _sample_rows(frame, *, size, seed):
    """Deterministic eval sample: a positive fraction <= 1, an integral count, or all rows."""
    count = len(frame) if size is None else (max(1, int(len(frame) * size)) if size <= 1 else int(size))
    return frame.sample(n=min(count, len(frame)), random_state=seed)


def _evaluation_fingerprint(settings, args, data, *, split):
    """Identity of the shared evaluation sample; cached scores are reused only on a match."""
    task_model = _model_config(args) or settings.get("task_model")
    # Validation is the run's fixed set; eval.size and eval.seed only sample the test split.
    sampled = split == "test"
    identity = {"dataset": settings.get("dataset"), "task_model": task_model,
                "task_predictor": settings.get("task_predictor"), "split": split,
                "size": args.eval.size if sampled else None, "seed": args.eval.seed if sampled else None,
                "columns": list(data.columns), "dtypes": [str(dtype) for dtype in data.dtypes],
                "rows": hash_pandas_object(data, index=True).tolist()}
    text = json.dumps(identity, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_stamp(path):
    stat = os.stat(path)
    return {"eval_size_bytes": stat.st_size, "eval_mtime_ns": stat.st_mtime_ns}


def _load_cache(path):
    entries = {}
    if not path.is_file():
        return entries
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                entry = json.loads(line)
                entries[(entry["prompt_id"], entry["fingerprint"])] = entry
    return entries


def _cached_result(entry, metrics):
    if entry is None or not os.path.isfile(entry["path"]) or _file_stamp(entry["path"]) != entry["stamp"]:
        return None
    if any(name not in scores for scores in entry["metrics"].values() for name in metrics):
        return None
    return {key: entry[key] for key in ("prompt_id", "metrics", "path")}


def _cache_entry(cache_path, result, *, fingerprint, split, args, num_samples):
    """Append one evaluated prompt to the JSONL cache."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            **result, "fingerprint": fingerprint, "stamp": _file_stamp(result["path"]),
            "split": split, "size": args.eval.size if split == "test" else None,
            "seed": args.eval.seed if split == "test" else None, "num_samples": num_samples,
        }, default=str) + "\n")


def _row_keys(frame, columns):
    return [json.dumps([str(row[c]) for c in columns]) for _, row in frame.iterrows()]


def _reuse_training_predictions(*, run_dir, prompt_id, frame, dataset, metrics, args, settings):
    """Score a prompt from the predictions training logged on the validation set.

    Reused only when the evaluation task model is the training one (no ``eval.task_llm``
    or the same model name) and the logged rows are exactly *frame*. The scored copy is
    written as ``evals/eval_prompt_id_<id>_split_val.parquet``. Returns None otherwise.
    """
    import pandas as pd

    from prompt_moose.context_manager import score_evidence, val_evidence_path

    model = _model_config(args)
    trained = settings.get("task_model") or {}
    if model is not None and model.get("name") != trained.get("name"):
        return None
    source = Path(val_evidence_path(run_dir, prompt_id))
    if not source.is_file():
        return None
    evidence = pd.read_parquet(source)
    tasks = dataset.tasks
    gt_columns = [f"gt_{t.task_name}" for t in tasks]
    if len(evidence) != len(frame) or any(c not in evidence for c in gt_columns):
        return None
    inputs = pd.DataFrame([dict(value) for value in evidence["inputs"]])
    if any(c not in inputs for c in dataset.input_cols):
        return None
    columns = [*dataset.input_cols, *[t.gt_col for t in tasks]]
    observed = pd.concat([inputs[dataset.input_cols],
                          evidence[gt_columns].set_axis([t.gt_col for t in tasks], axis=1)], axis=1)
    if _row_keys(observed, columns) != _row_keys(frame.reset_index(drop=True), columns):
        return None
    scores = score_evidence(evidence, tasks=tasks, metrics=metrics, dataset=dataset)
    for task, by_metric in scores.items():
        for name, score in by_metric.items():
            evidence[f"{task}_{name}"] = score["value"]
    path = Path(run_dir) / "evals" / f"eval_prompt_id_{prompt_id}_split_val.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    evidence.to_parquet(path, engine="pyarrow", index=False)
    return {"prompt_id": prompt_id, "metrics": scores, "path": str(path)}


def _evaluate_split(*, context, cache_path, cache, prompt_ids, needed, split, frame, dataset, args, settings,
                    reuse=None):
    """Evaluate *prompt_ids* on one split, reusing cached evidence and updating the cache.

    ``reuse(prompt_id)`` may supply a result from existing predictions before the model is called.
    """
    fingerprint = _evaluation_fingerprint(settings, args, frame, split=split)
    results = []
    for prompt_id in prompt_ids:
        result = _cached_result(cache.get((prompt_id, fingerprint)), needed)
        if result is None and reuse is not None:
            result = reuse(prompt_id)
            if result is not None:
                _cache_entry(cache_path, result, fingerprint=fingerprint, split=split, args=args,
                             num_samples=len(frame))
                cache[(prompt_id, fingerprint)] = {
                    **result, "fingerprint": fingerprint, "stamp": _file_stamp(result["path"]),
                }
        if result is None:
            result = context.evaluate_prompt(
                prompt_id, needed, split=split, dataset=dataset, model_config=_model_config(args),
                evaluation_data=frame, verbosity=args.run.verbosity, print_metrics=False,
            )
            result = {key: result[key] for key in ("prompt_id", "metrics", "path")}
            _cache_entry(cache_path, result, fingerprint=fingerprint, split=split, args=args,
                         num_samples=len(frame))
            cache[(prompt_id, fingerprint)] = {
                **result, "fingerprint": fingerprint, "stamp": _file_stamp(result["path"]),
            }
        results.append(result)
    return results, fingerprint


def _evaluate_pareto(args, *, context, run_dir, settings, dataset, test_data, metrics, val_size=None):
    """Select the reported group on validation, then report it once on the test split."""
    import numpy as np

    from prompt_moose.pareto_sampling import (
        hypervolume,
        objective_vector,
        sample_pareto_groups,
    )
    from prompt_moose.prompt_artifacts import list_prompt_ids

    pareto = args.eval.pareto
    objectives = args.eval.pareto_metrics()
    needed = list(dict.fromkeys([*metrics, *objectives]))
    prompt_ids = list_prompt_ids(run_dir)
    if len(prompt_ids) == 0:
        raise ValueError("Run has no saved prompts for Pareto sampling")

    val_data = dataset.val()
    if len(val_data) == 0:
        raise ValueError(
            "Pareto selection needs a validation split, but dataset.val() is empty. "
            "The run's saved evaluation_settings.dataset has val_fraction="
            f"{(settings.get('dataset') or {}).get('val_fraction')!r} and val_size="
            f"{(settings.get('dataset') or {}).get('val_size')!r}. Set a positive val_fraction or val_size "
            "in that saved dataset block (run_summary.json), or provide a val source, so the reported group "
            "is chosen without looking at the test split."
        )
    # The run's single validation set: the first val_size rows training ranked prompts on.
    if val_size is not None:
        val_data = val_data.head(int(val_size))

    evals_dir = Path(run_dir) / "evals"
    cache_path = evals_dir / CACHE_NAME
    cache = _load_cache(cache_path)

    reused: List[str] = []

    def reuse(prompt_id):
        result = _reuse_training_predictions(run_dir=run_dir, prompt_id=prompt_id, frame=val_data,
                                             dataset=dataset, metrics=needed, args=args, settings=settings)
        if result is not None:
            reused.append(prompt_id)
        return result
    selection, selection_fingerprint = _evaluate_split(
        context=context, cache_path=cache_path, cache=cache, prompt_ids=prompt_ids, needed=needed,
        split="val", frame=val_data, dataset=dataset, args=args, settings=settings, reuse=reuse,
    )
    if reused:
        print(f"moose eval: reused training-time validation predictions for {len(reused)} of "
              f"{len(prompt_ids)} prompts (same task model).", file=sys.stderr)
    _print_evaluation_table(selection, needed)
    frame, info = sample_pareto_groups(
        [{"prompt_id": r["prompt_id"], "eval_path": str(Path(r["path"]).resolve()), "metrics": r["metrics"]}
         for r in selection],
        pareto_sample_size=pareto.pareto_sample_size, max_sampled_combinations=pareto.max_sampled_combinations,
        metrics=objectives, reference_point=pareto.reference_point, seed=args.eval.seed,
        task_value_ranges=(
            None if pareto.reference_point is not None
            else _task_value_ranges(settings.get("dataset") or {})
        ),
    )
    pareto_dir = evals_dir / "pareto"
    pareto_dir.mkdir(parents=True, exist_ok=True)
    stem = f"pareto_sample_size_{info['pareto_sample_size']}_samples_{pareto.max_sampled_combinations}"
    samples_path = pareto_dir / f"{stem}.parquet"
    frame.to_parquet(samples_path, engine="pyarrow", index=False)
    best = frame.loc[frame["hv"].idxmax()]
    if len(frame) > 1 and float(frame["hv"].max()) == 0.0:
        print(
            "moose eval: every sampled group has zero validation hypervolume, so the reported group is "
            "the first sampled one. A prompt that scores the worst attainable value on an objective "
            "contributes no volume; set eval.pareto.reference_point below that value to separate them.",
            file=sys.stderr,
        )
    selected_ids: List[str] = [p["id"] for p in best["prompt_ids"]["prompts"]]

    reported, report_fingerprint = _evaluate_split(
        context=context, cache_path=cache_path, cache=cache, prompt_ids=selected_ids, needed=needed,
        split="test", frame=test_data, dataset=dataset, args=args, settings=settings,
    )
    reference = np.asarray(info["reference_point"], dtype=float)
    tasks: List[str] = list(selection[0]["metrics"])
    test_points = [
        vector for vector in (objective_vector(r["metrics"], tasks, objectives) for r in reported)
        if vector is not None
    ]
    test_hv: Optional[float] = (
        hypervolume(np.asarray(test_points, dtype=float), reference)
        if len(test_points) == len(selected_ids) else None
    )
    summary = {
        "selection_split": "val", "report_split": "test",
        "selection_fingerprint": selection_fingerprint, "report_fingerprint": report_fingerprint,
        "best_sample_id": int(best["sample_id"]), "hv": float(best["hv"]), "test_hv": test_hv,
        "prompts": best["prompt_ids"]["prompts"],
        "test_prompts": [
            {"id": r["prompt_id"],
             "metrics": {task: {name: scores[name]["value"] for name in objectives}
                         for task, scores in r["metrics"].items()}}
            for r in reported
        ],
        "num_samples": len(frame),
        "validation_rows": len(val_data), "test_rows": len(test_data),
        "max_sampled_combinations": pareto.max_sampled_combinations,
        "requested_pareto_sample_size": pareto.pareto_sample_size, "metrics": objectives,
        "eval_cache": str(cache_path.resolve()), "samples_path": str(samples_path.resolve()),
        "seed": args.eval.seed, **info,
    }
    summary_path = pareto_dir / f"{stem}.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print()
    if info["skipped"]:
        print(f"Skipped prompts without every objective value: {', '.join(info['skipped'])}")
    print(f"Pareto front ID (sample_id): {summary['best_sample_id']} "
          f"of {len(frame)} sampled groups (size {info['pareto_sample_size']}, "
          f"Pareto front {info['front_size']} of {info['pool_size']} evaluated prompts)")
    print(f"Validation hypervolume (selection): {summary['hv']:.6g}")
    print(f"Objectives: {', '.join(info['objectives'])}; reference point: {info['reference_point']}")
    headers = ["ID", *info["objectives"], "EvalPath"]
    rows = [[p["id"], *(f"{v:.6g}" for v in info["prompt_objectives"][p["id"]]), p["eval-path"]]
            for p in summary["prompts"]]
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(text.ljust(width) for text, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(text.ljust(width) for text, width in zip(row, widths)))
    print(f"Samples: {samples_path}")
    print(f"Summary: {summary_path}")
    print()
    print(f"Selected group on the test split ({len(test_data)} rows, {len(reported)} prompts):")
    _print_evaluation_table(reported, needed)
    if test_hv is None:
        print("Test hypervolume: N/A (a selected prompt lacks an objective value)")
    else:
        print(f"Test hypervolume: {test_hv:.6g}")
    return 0


def evaluate(args):
    from prompt_moose.context_manager import SingleRunContext

    metrics = args.eval.metrics
    run_dir = args.run.output_dir
    with (Path(run_dir) / "run_summary.json").open(encoding="utf-8") as stream:
        run_summary = json.load(stream)
    config = run_summary.get("config") or {}
    val_size = (run_summary.get("validation_set") or {}).get("val_size", config.get("val_size"))
    algo_name = config.get("algo_name") or config.get("algorithm")
    if not isinstance(algo_name, str) or not algo_name:
        raise ValueError("Run summary must specify an algorithm name for evaluation")
    pareto = getattr(args.eval, "pareto", None)
    pareto_requested = pareto is not None and pareto.pareto_sample_size is not None
    selected = args.eval.prompts
    from ._prompt_selection import (
        default_selection,
        parse_prompt_ids,
        resolve_prompt_ids,
    )
    # Explicit prompt IDs always win: only those prompts are evaluated.
    pareto_mode = selected is None and pareto_requested
    if selected is None:
        selected = default_selection(run_dir)
    elif pareto_requested:
        print("moose eval: eval.prompts is set; eval.pareto is disabled "
              "and only the selected prompts are evaluated.", file=sys.stderr)
    if not pareto_mode:
        prompt_ids = resolve_prompt_ids(run_dir, parse_prompt_ids(selected))
    from prompt_moose.runtime_config import DatasetConfig

    settings = config.get("evaluation_settings") or {}
    if settings.get("dataset") is None:
        raise ValueError("Run has no reconstructable dataset for evaluation")
    size = args.eval.size
    dataset_settings = dict(settings["dataset"])
    if size is not None:
        # An explicit eval.size replaces the run's saved test_size: sample from the full test file.
        dataset_settings["test_size"] = None
    dataset = DatasetConfig(**dataset_settings).build()
    data = dataset.test()
    if data.empty:
        raise ValueError("Evaluation test split is empty")
    count = len(data) if size is None else (max(1, int(len(data) * size)) if size <= 1 else int(size))
    if count > len(data):
        print(f"moose eval: eval.size {int(size)} exceeds the {len(data)} test rows; "
              f"evaluating all {len(data)}.", file=sys.stderr)
    data = _sample_rows(data, size=size, seed=args.eval.seed)
    context = SingleRunContext.of(algo_name, run_dir=run_dir)
    if pareto_mode:
        return _evaluate_pareto(args, context=context, run_dir=run_dir, settings=settings,
                                dataset=dataset, test_data=data, metrics=metrics, val_size=val_size)
    results = []
    if FINAL_FRONT in selected and isinstance(context, EmoPromptSingleRunContext):
        result = context.evaluate_final_front(
            metrics, dataset=dataset, evaluation_data=data, verbosity=args.run.verbosity,
            model_config=_model_config(args),
        )
        results.append({key: result[key] for key in ("prompt_id", "metrics", "path")})
        prompt_ids = resolve_prompt_ids(run_dir, [value for value in selected if value != FINAL_FRONT])
    for prompt_id in prompt_ids:
        result = context.evaluate_prompt(
            prompt_id, metrics, split="test", dataset=dataset, model_config=_model_config(args),
            evaluation_data=data, verbosity=args.run.verbosity, print_metrics=False,
        )
        results.append({key: result[key] for key in ("prompt_id", "metrics", "path")})
    _print_evaluation_table(results, metrics)
    return 0


def main(argv=None):
    arguments, force_decisions = split_force_decisions_flag(list(sys.argv[1:] if argv is None else argv))
    try:
        _, runtime, _ = load_command_args(arguments, command="eval")
        if force_decisions:
            if runtime.config.eval.task_llm is None:
                raise ValueError("--force-decisions needs an explicit eval.task_llm (e.g. --eval.task-llm.name ...) "
                                 "so the decision predictor replaces the run's saved one")
            force_task_decisions(runtime.config.eval.task_llm)
        return evaluate(runtime.config)
    except (OSError, ValueError, KeyError) as exc:
        print(f"moose eval: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
