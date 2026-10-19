"""Generate an algorithm's initial-prompt YAML template."""
from pydantic_settings import SettingsConfigDict

from ._args import run_command
from ._generation import AlgorithmConfigArgs


class PromptConfigArgs(AlgorithmConfigArgs):
    command = "gen-prompt-config"
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo gen-prompt-config", env_prefix="PROMPTMOO_GEN_PROMPT_",
    )


def generate(args: PromptConfigArgs):
    return args.generator().generate_section("prompt", filepath=args.path, overwrite=args.overwrite)


def main(argv=None):
    return run_command(PromptConfigArgs, generate, argv)
