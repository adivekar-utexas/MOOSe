"""Training and saved-prompt evaluation commands (no evaluation during training)."""
import copy
from pathlib import Path
import sys

import yaml


def _load_mapping(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            value = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML/JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    return value


def _dataset_sections(path):
    from prompt_moo.runtime_config import DatasetConfig

    path = Path(path).resolve()
    document = _load_mapping(path)
    if not isinstance(document.get("dataset"), dict):
        raise ValueError(f"{path}: dataset section must be a mapping")
    if not isinstance(document.get("task_losses"), dict) or not document["task_losses"]:
        raise ValueError(f"{path}: task_losses section must be a nonempty mapping")
    dataset = DatasetConfig(**document["dataset"]).model_dump(exclude={"setup"})
    # Runtime schema predates the optional download-refresh setting.
    if not dataset.get("force_download"):
        dataset.pop("force_download", None)
    dataset["data_dir"] = str(path.parent / dataset["data_dir"])
    dataset["path"] = {split: str(path.parent / value) for split, value in dataset["path"].items()}
    return dataset, document["task_losses"]


def load_training_config(dataset_path, algorithm_path, *, initial_prompt_path=None,
                         output_dir=None, start_step=None, verbosity=None):
    """Compose and validate separated training files without creating model pools.

    Return ``(generator, config, root)``; ``root`` is the algorithm file's
    parent Path, suitable as ``base_dir=str(root)`` for generator.instantiate.
    Dataset data paths resolve relative to the dataset file. An explicit prompt
    path resolves relative to the working directory; an algorithm's stored
    prompt reference resolves relative to the algorithm file. Non-None run
    overrides replace values in the file. YAML prompt sections and saved JSON
    prompt artifacts are supported. Invalid input raises ValueError or OSError.
    """
    import prompt_moo.algorithm
    from prompt_moo.config_generator import get_config_generator

    path = Path(algorithm_path).resolve()
    config = _load_mapping(path)
    algorithm = config.get("algorithm")
    if not isinstance(algorithm, dict) or not algorithm.get("name"):
        raise ValueError("Algorithm config requires algorithm.name")
    generator = get_config_generator(algorithm["name"])()
    # Separated templates are assembled before native runtime validation.
    config = copy.deepcopy(config)
    config["config_version"] = 2
    algorithm = config["algorithm"]
    algorithm.pop("dataset", None)
    algorithm.pop("task_losses", None)
    config["dataset"], config["task_losses"] = _dataset_sections(dataset_path)
    initial = str(initial_prompt_path) if initial_prompt_path is not None else None
    if initial is None:
        initial = algorithm.get("initial_prompt")
        if isinstance(initial, str):
            initial = str(path.parent / initial)
    if isinstance(initial, str):
        initial_path = Path(initial).resolve()
        document = _load_mapping(initial_path)
        if "prompt" in document:
            if not isinstance(document["prompt"], dict):
                raise ValueError("Prompt section must be a mapping")
            algorithm["prompt"] = document["prompt"]
            algorithm.pop("initial_prompt", None)
        else:
            algorithm["initial_prompt"] = str(initial_path)
            algorithm.setdefault("prompt", {})["initial_instructions"] = None
    run = config.setdefault("run", {})
    for key, value in (("output_dir", output_dir), ("start_step", start_step), ("verbosity", verbosity)):
        if value is not None:
            run[key] = str(value) if key == "output_dir" else value
    generator.validate(config)
    return generator, config, path.parent


def train(args):
    generator, config, root = load_training_config(
        args.dataset, args.algo, initial_prompt_path=args.initial_prompt,
        output_dir=args.output_dir, start_step=args.start_step, verbosity=args.verbosity,
    )
    context = None
    try:
        algorithm, context = generator.instantiate(config, base_dir=str(root))
        result = algorithm.train(
            dataset=context.dataset, initial_prompt=context.initial_prompt,
            output_dir=config["run"].get("output_dir"),
            start_step=config["run"].get("start_step", 1),
        )
        print(result["output_dir"])
    finally:
        if context is not None:
            seen = set()
            for pool in context.llms.values():
                if id(pool) in seen:
                    continue
                seen.add(id(pool))
                try:
                    pool.stop()
                except Exception as exc:
                    print(f"promptmoo train: failed to stop pool: {exc}", file=sys.stderr)
    return 0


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


def evaluate(args):
    from prompt_moo.context_manager import SingleRunContext

    metrics = _metrics(args.metrics)
    import json

    with (Path(args.run_dir) / "run_summary.json").open(encoding="utf-8") as stream:
        config = json.load(stream).get("config") or {}
    algo_name = config.get("algo_name") or config.get("algorithm")
    if not isinstance(algo_name, str) or not algo_name:
        raise ValueError("Run summary must specify an algorithm name for evaluation")
    context = SingleRunContext.of(algo_name, run_dir=args.run_dir)
    context.evaluate_prompt(args.prompt_id, metrics, split=args.split,
                            batch_size=args.batch_size, verbosity=args.verbosity)
    print(context.eval_prompt_path(args.prompt_id))
    return 0


def _positive(value):
    import argparse

    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _nonnegative(value):
    import argparse

    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def add_commands(commands):
    command = commands.add_parser("train", help="Optimize prompts using dataset and algorithm YAML files.")
    command.add_argument("--dataset", required=True)
    command.add_argument("--algo", required=True)
    command.add_argument("--algo.initial_prompt", dest="initial_prompt", help="Prompt section YAML or saved prompt JSON.")
    command.add_argument("--output-dir", dest="output_dir")
    command.add_argument("--start-step", type=_positive)
    command.add_argument("--verbosity", type=_nonnegative)
    command.set_defaults(handler=train)
    command = commands.add_parser("eval", help="Evaluate a saved prompt independently of training.")
    command.add_argument("--dir", dest="run_dir", required=True)
    command.add_argument("--id", dest="prompt_id", type=_nonnegative, required=True)
    command.add_argument("--metrics", nargs="+", default=["accuracy"], help="Names separated by spaces/commas, or '[accuracy,mae]'.")
    command.add_argument("--split", choices=("train", "val", "test"), default="test")
    command.add_argument("--batch-size", type=_positive)
    command.add_argument("--verbosity", type=_nonnegative, default=1)
    command.set_defaults(handler=evaluate)
