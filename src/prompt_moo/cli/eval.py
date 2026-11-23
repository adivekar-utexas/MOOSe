"""Evaluate saved content-hash prompt IDs using typed configuration."""
import json
import sys
from pathlib import Path

from prompt_moo.algorithm.emoprompt import EmoPromptSingleRunContext

from .common import load_command_args


def _print_evaluation_table(results, metrics):
    from prompt_moo.metrics import Metric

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
                value = score["value"]
                display = Metric.get_subclass(name)(value=value).display_score if value is not None else "N/A"
                row.extend([display, score["direction"]])
            row.append(str(result["path"]))
            rows.append(row)
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(text.ljust(width) for text, width in zip(headers, widths)))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(text.ljust(width) for text, width in zip(row, widths)))


def evaluate(args):
    from prompt_moo.context_manager import SingleRunContext

    metrics = args.eval.eval_metrics
    run_dir = args.run.output_dir
    with (Path(run_dir) / "run_summary.json").open(encoding="utf-8") as stream:
        config = json.load(stream).get("config") or {}
    algo_name = config.get("algo_name") or config.get("algorithm")
    if not isinstance(algo_name, str) or not algo_name:
        raise ValueError("Run summary must specify an algorithm name for evaluation")
    from ._prompt_selection import parse_prompt_ids, resolve_prompt_ids
    prompt_ids = resolve_prompt_ids(run_dir, parse_prompt_ids(args.eval.prompts_to_eval))
    from prompt_moo.runtime_config import DatasetConfig

    settings = config.get("evaluation_settings") or {}
    if settings.get("dataset") is None:
        raise ValueError("Run has no reconstructable dataset for evaluation")
    dataset = DatasetConfig(**settings["dataset"]).build()
    data = dataset.test()
    if data.empty:
        raise ValueError("Evaluation test split is empty")
    size = args.eval.eval_size
    count = len(data) if size is None else (max(1, int(len(data) * size)) if size <= 1 else int(size))
    data = data.sample(n=min(count, len(data)), random_state=args.eval.seed)
    context = SingleRunContext.of(algo_name, run_dir=run_dir)
    results = []
    if "best" in args.eval.prompts_to_eval and isinstance(context, EmoPromptSingleRunContext):
        result = context.evaluate_final_front(
            metrics, dataset=dataset, evaluation_data=data, verbosity=args.run.verbosity,
        )
        results.append({key: result[key] for key in ("prompt_id", "metrics", "path")})
        prompt_ids = resolve_prompt_ids(run_dir, [value for value in args.eval.prompts_to_eval if value != "best"])
    for prompt_id in prompt_ids:
        result = context.evaluate_prompt(
            prompt_id, metrics, split="test", dataset=dataset,
            evaluation_data=data, verbosity=args.run.verbosity, print_metrics=False,
        )
        results.append({key: result[key] for key in ("prompt_id", "metrics", "path")})
    _print_evaluation_table(results, metrics)
    return 0


def main(argv=None):
    try:
        _, runtime, _ = load_command_args(argv, command="eval")
        return evaluate(runtime.config)
    except (OSError, ValueError, KeyError) as exc:
        print(f"promptmoo eval: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
