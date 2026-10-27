"""Fixed-selector algorithm selection shared by template commands."""
from pydantic import Field, create_model, model_validator
from pydantic_settings import CliImplicitFlag, SettingsConfigDict

from prompt_moo.config_generator import ALGORITHM_GENERATORS, get_config_generator
from .common import CommandArgs


class GenerationArgs(CommandArgs):
    model_config = SettingsConfigDict(cli_kebab_case=False)
    path: str = Field(description="Destination YAML file.", min_length=1)
    overwrite: CliImplicitFlag[bool] = Field(False, description="Replace an existing file.")

    @model_validator(mode="after")
    def check_algorithm(self):
        if len(self.selected_algorithms()) != 1:
            raise ValueError("Select exactly one algorithm flag")
        return self

    def selected_algorithms(self):
        return [alias for alias in ALGORITHM_GENERATORS if getattr(self, alias.replace("-", "_"))]

    def generator(self):
        return get_config_generator(self.selected_algorithms()[0])()


AlgorithmConfigArgs = create_model(
    "AlgorithmConfigArgs", __base__=GenerationArgs,
    **{alias.replace("-", "_"): (CliImplicitFlag[bool], Field(False, description=f"Select {get_config_generator(alias).algo_name}."))
       for alias in sorted(ALGORITHM_GENERATORS)},
)
AlgorithmConfigArgs.model_config["cli_shortcuts"] = {"text_g": "text-g"}
