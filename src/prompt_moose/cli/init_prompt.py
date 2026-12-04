"""Generate an algorithm-independent initial-prompt YAML template."""
from pydantic import Field
from pydantic_settings import CliImplicitFlag, SettingsConfigDict

from ._command import CommandArgs, run_command


class PromptConfigArgs(CommandArgs):
    command = "init prompt"
    model_config = SettingsConfigDict(
        cli_prog_name="moose init prompt", env_prefix="MOOSE_INIT_PROMPT_",
    )
    path: str = Field(description="Destination YAML file.", min_length=1)
    overwrite: CliImplicitFlag[bool] = Field(False, description="Replace an existing file.")


def generate(args: PromptConfigArgs):
    from prompt_moose.config_generator import generate_prompt_config

    return generate_prompt_config(filepath=args.path, overwrite=args.overwrite)


def main(argv=None):
    return run_command(schema=PromptConfigArgs, handler=generate, argv=argv)
