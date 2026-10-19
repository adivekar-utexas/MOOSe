"""Generate an algorithm and run YAML template."""
from pydantic_settings import SettingsConfigDict

from ._args import run_command
from ._generation import AlgorithmConfigArgs


class AlgoConfigArgs(AlgorithmConfigArgs):
    command = "gen-algo-config"
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo gen-algo-config", env_prefix="PROMPTMOO_GEN_ALGO_",
        cli_shortcuts={"text_g": "text-g", "dataset_path": "dataset-path",
                       "initial_prompt_path": "initial-prompt-path"},
    )
    dataset_path: str = "my_dataset.yaml"
    initial_prompt_path: str = "my_initial_prompts.yaml"


def generate(args: AlgoConfigArgs):
    return args.generator().generate_section(
        "algo", filepath=args.path, overwrite=args.overwrite,
        dataset_path=args.dataset_path, initial_prompt_path=args.initial_prompt_path,
    )


def main(argv=None):
    return run_command(AlgoConfigArgs, generate, argv)
