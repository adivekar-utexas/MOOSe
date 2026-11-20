"""Export saved run prompts as one reusable prompt configuration."""
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import CliImplicitFlag, SettingsConfigDict
import yaml

from .common import CommandArgs, run_command
from .common import load_mapping
from ._prompt_selection import parse_prompt_ids, resolve_prompt_ids


class ExportPromptArgs(CommandArgs):
    command = "export-prompt"
    model_config = SettingsConfigDict(
        cli_prog_name="promptmoo export-prompt", env_prefix="PROMPTMOO_EXPORT_PROMPT_",
    )
    cfg_path: str = Field(description="Algorithm YAML containing run.output_dir.")
    ids: list[str] = Field(min_length=1, description="Saved six-character lowercase hash IDs or best.")
    location: str = Field(min_length=1, description="Destination prompt configuration YAML file.")
    overwrite: CliImplicitFlag[bool] = Field(False, description="Replace an existing destination file.")

    @field_validator("ids", mode="before")
    @classmethod
    def check_ids(cls, values):
        return parse_prompt_ids(values)


def export_prompt(args):
    from prompt_moo.prompt_template import PromptTemplate
    from prompt_moo.prompt_artifacts import prompt_artifact_path

    destination = Path(args.location)
    if destination.exists() and not args.overwrite:
        raise ValueError(f"{destination} already exists; use --overwrite to replace it")
    config = load_mapping(args.cfg_path)
    run = config.get("run")
    output_dir = run.get("output_dir") if isinstance(run, dict) else None
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("Algorithm config requires a nonempty run.output_dir for export")
    run_dir = Path(output_dir)
    ids = resolve_prompt_ids(run_dir, args.ids)
    shared = None
    instructions = {}
    for prompt_id in ids:
        source = prompt_artifact_path(run_dir, prompt_id)
        prompt = PromptTemplate.load_artifact(str(source))
        fields = {key: getattr(prompt, key) for key in (
            "prefix", "skeleton", "evaluation_directive", "task_output_formats",
            "task_output_mappings", "input_col_labels",
        )}
        if shared is not None and fields != shared:
            raise ValueError("Selected prompts must share all rendering fields; export differing prompts to separate files")
        if instructions and set(prompt.instruction) != set(next(iter(instructions.values()))):
            raise ValueError("Selected prompts must have the same task names")
        shared = fields
        instructions[prompt_id] = {name: value.model_dump() for name, value in prompt.instruction.items()}
    document = {"prompt": {**shared, "initial_instruction": instructions}}
    rendered = yaml.safe_dump(document, sort_keys=False, allow_unicode=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
        stream.write(rendered)
    print(str(destination))
    return str(destination)


def main(argv=None):
    return run_command(ExportPromptArgs, export_prompt, argv)
