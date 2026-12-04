"""Generate an experiment (algorithm, run, eval and inference) YAML template."""
from pydantic_settings import SettingsConfigDict

from ._command import run_command
from ._generation import AlgorithmConfigArgs


class AlgoConfigArgs(AlgorithmConfigArgs):
    command = "init expt"
    model_config = SettingsConfigDict(
        cli_prog_name="moose init expt", env_prefix="MOOSE_INIT_EXPT_",
    )
    dataset_path: str = "my_dataset.yaml"
    initial_prompt_path: str = "my_initial_prompts.yaml"


def generate(args: AlgoConfigArgs):
    return args.generator().generate_section(
        "algo", filepath=args.path, overwrite=args.overwrite,
        dataset_path=args.dataset_path, initial_prompt_path=args.initial_prompt_path,
    )


def main(argv=None):
    return run_command(schema=AlgoConfigArgs, handler=generate, argv=argv)
