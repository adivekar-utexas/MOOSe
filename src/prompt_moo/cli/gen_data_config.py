"""Generate dataset and task-loss YAML templates using Morphic CLI parsing."""
import sys

from pydantic import Field, model_validator
from pydantic_settings import CliImplicitFlag, SettingsConfigDict

from .common import CommandArgs, run_command


class DatasetConfigArgs(CommandArgs):
    command = "gen-dataset-cfg"
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo gen-dataset-cfg", env_prefix="PROMPTMOO_GEN_DATASET_",
    )

    hf: CliImplicitFlag[bool] = Field(False, description="Generate a Hugging Face dataset template.")
    file: CliImplicitFlag[bool] = Field(False, description="Generate a local CSV/Parquet dataset template.")
    path: str = Field(description="Destination YAML file.", min_length=1)
    overwrite: CliImplicitFlag[bool] = Field(False, description="Replace an existing file.")

    @model_validator(mode="after")
    def check_mode(self):
        if self.hf == self.file:
            raise ValueError("Select exactly one dataset mode: --hf or --file")
        return self


def generate(args: DatasetConfigArgs):
    from prompt_moo.config_generator import generate_dataset_config

    return generate_dataset_config(
        filepath=args.path, mode="huggingface" if args.hf else "file",
        overwrite=args.overwrite,
    )


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "gen-dataset-cfg":
        arguments = arguments[1:]
    return run_command(DatasetConfigArgs, generate, arguments)
