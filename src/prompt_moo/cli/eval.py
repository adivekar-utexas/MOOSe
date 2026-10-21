"""Evaluate saved prompts on a shared test sample."""
from pathlib import Path
import json
import yaml

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from ._args import CommandArgs, run_command
from ._config import load_mapping as _load_mapping


class EvalConfigArgs(CommandArgs):
    command = "eval"
    list_options = ("--ids", "--id", "--prompt-ids", "--metrics")
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo eval", env_prefix="PROMPTMOO_EVAL_",
        cli_shortcuts={"prompt-ids": ["ids", "id"]},
    )

    config_path: str = Field(description="Algorithm YAML containing run.output_dir (relative to the working directory).")
    prompt_ids: list[int | str] = Field(min_length=1, description="Saved numeric IDs or best for the final training selection.")
    metrics: list[str] = Field(default_factory=lambda: ["accuracy"])
    eval_size: float | None = Field(None, gt=0, allow_inf_nan=False)
    seed: int = Field(42, ge=0)
    verbosity: int = Field(1, ge=0)

    @classmethod
    def normalize_list(cls, option, values):
        return _metrics(values) if option == "--metrics" else values

    @field_validator("seed", "verbosity", mode="before")
    @classmethod
    def check_integer(cls, value):
        if isinstance(value, str):
            int(value)
        return value

    @field_validator("prompt_ids", mode="before")
    @classmethod
    def check_integer_ids(cls, values):
        result = []
        for value in values:
            if value == "best":
                result.append(value)
            else:
                if isinstance(value, bool) or not isinstance(value, (str, int)):
                    raise ValueError("prompt IDs must be nonnegative integers or best")
                ident = int(value)
                if ident < 0:
                    raise ValueError("prompt IDs must be nonnegative")
                result.append(ident)
        return result

    @field_validator("metrics")
    @classmethod
    def check_metrics(cls, values):
        return _metrics(values)

    @field_validator("eval_size")
    @classmethod
    def check_size(cls, value):
        if value is not None and value > 1 and not value.is_integer():
            raise ValueError("must be a positive fraction <= 1 or an integral count")
        return value

def _metrics(values):
    names = []
    for value in values:
        value = value.strip()
        if value.startswith("["):
            try:
                parsed = yaml.safe_load(value)
            except yaml.YAMLError as exc:
                raise ValueError("metrics must be a valid list of names") from exc
            if not isinstance(parsed, list):
                raise ValueError("metrics must be a list of names")
            names.extend(parsed)
        else:
            names.extend(part.strip() for part in value.split(","))
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("metrics must be a nonempty list of names")
    return list(dict.fromkeys(name.strip() for name in names))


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

    metrics = args.metrics

    algorithm_config = _load_mapping(args.config_path)
    run = algorithm_config.get("run")
    output_dir = run.get("output_dir") if isinstance(run, dict) else None
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("Algorithm config requires a nonempty run.output_dir for evaluation")
    run_dir = str(Path(output_dir))
    with (Path(run_dir) / "run_summary.json").open(encoding="utf-8") as stream:
        config = json.load(stream).get("config") or {}
    algo_name = config.get("algo_name") or config.get("algorithm")
    if not isinstance(algo_name, str) or not algo_name:
        raise ValueError("Run summary must specify an algorithm name for evaluation")
    prompt_ids = []
    for selected in args.prompt_ids:
        if selected == "best":
            best_path = Path(run_dir) / "best_prompt.json"
            if not best_path.is_file():
                raise ValueError("Run has no best_prompt.json; best requires a completed training run with a saved final selection")
            with best_path.open(encoding="utf-8") as stream:
                library = json.load(stream).get("prompt", {}).get("initial_instruction")
            if not isinstance(library, dict) or not library:
                raise ValueError("best_prompt.json must contain a nonempty prompt.initial_instruction mapping")
            for key in library:
                if not isinstance(key, str) or not key.isdecimal():
                    raise ValueError("best_prompt.json instruction IDs must be nonnegative integers")
                prompt_ids.append(int(key))
        else:
            prompt_ids.append(selected)
    prompt_ids = list(dict.fromkeys(prompt_ids))
    for prompt_id in prompt_ids:
        if not (Path(run_dir) / "prompts" / f"prompt_id_{prompt_id}.json").is_file() and "best" in args.prompt_ids:
            raise ValueError(f"Saved prompt ID {prompt_id} required for evaluation is missing")
    from prompt_moo.runtime_config import DatasetConfig

    settings = config.get("evaluation_settings") or {}
    if settings.get("dataset") is None:
        raise ValueError("Run has no reconstructable dataset for evaluation")
    dataset = DatasetConfig(**settings["dataset"]).build()
    data = dataset.test()
    if data.empty:
        raise ValueError("Evaluation test split is empty")
    size = args.eval_size
    count = len(data) if size is None else (max(1, int(len(data) * size)) if size <= 1 else int(size))
    data = data.sample(n=min(count, len(data)), random_state=args.seed)
    context = SingleRunContext.of(algo_name, run_dir=run_dir)
    results = []
    for prompt_id in prompt_ids:
        result = context.evaluate_prompt(
            prompt_id, metrics, split="test", dataset=dataset,
            evaluation_data=data, verbosity=args.verbosity, print_metrics=False,
        )
        results.append({key: result[key] for key in ("prompt_id", "metrics", "path")})
    _print_evaluation_table(results, metrics)
    return 0





def main(argv=None):
    return run_command(EvalConfigArgs, evaluate, argv)
