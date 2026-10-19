"""Train prompts using separated dataset and algorithm configurations."""
import copy
from pathlib import Path
import sys

from pydantic import Field, field_validator
from pydantic_settings import SettingsConfigDict

from ._args import CommandArgs, run_command
from ._config import load_mapping as _load_mapping


class TrainConfigArgs(CommandArgs):
    command = "train"
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo train", env_prefix="PROMPTMOO_TRAIN_",
        cli_shortcuts={"initial-prompt": "algo.initial_prompt"},
    )

    dataset: str = Field(description="Dataset YAML file.")
    algo: str = Field(description="Algorithm YAML file.")
    initial_prompt: str | None = Field(None, description="Prompt section YAML or saved prompt JSON.")
    output_dir: str | None = None
    start_step: int | None = Field(None, gt=0)
    verbosity: int | None = Field(None, ge=0)

    @field_validator("start_step", "verbosity", mode="before")
    @classmethod
    def check_integer(cls, value):
        if isinstance(value, str):
            int(value)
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





def main(argv=None):
    return run_command(TrainConfigArgs, train, argv)
