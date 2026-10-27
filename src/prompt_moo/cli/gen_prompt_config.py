"""Generate an algorithm-independent initial-prompt YAML template."""
from pydantic import Field
from pydantic_settings import CliImplicitFlag, SettingsConfigDict

from .common import CommandArgs, run_command


class PromptConfigArgs(CommandArgs):
    command = "gen-prompt-cfg"
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo gen-prompt-cfg", env_prefix="PROMPTMOO_GEN_PROMPT_",
    )
    path: str = Field(description="Destination YAML file.", min_length=1)
    overwrite: CliImplicitFlag[bool] = Field(False, description="Replace an existing file.")


def generate(args: PromptConfigArgs):
    from prompt_moo.config_generator import generate_prompt_config

    return generate_prompt_config(filepath=args.path, overwrite=args.overwrite)


def main(argv=None):
    return run_command(PromptConfigArgs, generate, argv)
