"""Typed CLI schemas with native Morphic parsing and YAML settings sources."""
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Type

import yaml
from morphic import Typed
from pydantic import Field, create_model, field_validator, model_validator
from pydantic_settings import (
    CliPositionalArg,
    CliUnknownArgs,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from prompt_moose import config_generator

from . import COMMANDS
from ._help import show_help, wants_help

if TYPE_CHECKING:
    from prompt_moose.config_generator import AlgorithmConfigGenerator
from prompt_moose.runtime_config import DatasetConfig, InferenceArgs, LLMConfig

#: Temporary flag: treat the task model as a decision model even when LiteLLM does not list it as one.
FORCE_DECISIONS_FLAG = "--force-decisions"


def split_force_decisions_flag(argv):
    """Remove ``--force-decisions`` from ``argv``; return (remaining arguments, forced)."""
    remaining = [arg for arg in argv if arg != FORCE_DECISIONS_FLAG]
    return remaining, len(remaining) != len(argv)


def force_task_decisions(*task_llms) -> None:
    """Route these task models through the decision predictor (``--force-decisions``)."""
    from prompt_moose.runtime_config import force_decision_models

    names = force_decision_models(*(llm.name for llm in task_llms if llm is not None))
    print(f"moose: --force-decisions: treating {', '.join(names)} as decision model(s).", file=sys.stderr)


def require_yaml_path(path):
    path = Path(path)
    if path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError(f"{path}: configuration files must use .yaml or .yml")
    return path


def load_mapping(path):
    with require_yaml_path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: config root must be a mapping")
    return value


#: Main-YAML sections whose ``*_llm`` fields may reference an LLM YAML instead of an inline mapping.
LLM_REFERENCE_SECTIONS = ("train", "eval", "infer")
_LLM_FLAG = re.compile(r"--(?:train|eval|infer)\.[a-z0-9_-]+[-_]llm")


def load_llm_reference(reference: str, *, root: Path) -> Dict[str, Any]:
    """Settings of the LLM YAML ``reference`` (relative to ``root``): its single ``llm`` mapping."""
    path = (root / reference).resolve()
    document = load_mapping(path)
    settings = document.get("llm")
    if set(document) != {"llm"} or not isinstance(settings, dict):
        raise ValueError(f"{path}: an LLM config must contain only an `llm` mapping")
    return settings


def resolve_llm_references(values: Dict[str, Any], *, root: Path) -> Dict[str, Any]:
    """Replace string ``train/eval/infer.*_llm`` values with their referenced LLM settings."""
    for section in LLM_REFERENCE_SECTIONS:
        settings = values.get(section)
        if not isinstance(settings, dict):
            continue
        for key, value in settings.items():
            if key.endswith("_llm") and isinstance(value, str):
                settings[key] = load_llm_reference(value, root=root)
    return values


def resolve_llm_flags(argv: List[str], *, root: Path) -> List[str]:
    """Replace ``--<section>.<role>-llm FILE.yaml`` overrides with the file's settings as inline JSON.

    References resolve relative to ``root`` (the main YAML's directory), like ``--dataset``.
    Later dotted leaf flags (e.g. ``--train.task-llm.max-tokens``) still patch the loaded settings.
    """
    resolved: List[str] = []
    index = 0
    while index < len(argv):
        flag, separator, value = argv[index].partition("=")
        if _LLM_FLAG.fullmatch(flag) and (separator or index + 1 < len(argv)):
            if not separator:
                index += 1
                value = argv[index]
            if Path(value).suffix.lower() in (".yaml", ".yml"):
                value = json.dumps(load_llm_reference(value, root=root))
            resolved.extend([flag, value])
        else:
            resolved.append(argv[index])
        index += 1
    return resolved


class TrainArgs(Typed):
    """Base for algorithm-specific training settings, never a whole command."""


class ParetoArgs(Typed):
    pareto_sample_size: int | None = Field(None, gt=0, description=(
        "Prompts per sampled group (a subset sampled for hypervolume), not the Pareto-front size. "
        "Null disables group sampling; set it to evaluate every saved prompt and score sampled "
        "groups by hypervolume."))
    max_sampled_combinations: int = Field(10000, gt=0, description=(
        "Maximum number of distinct sampled groups of pareto_sample_size prompts."))
    metrics: list[str] | None = Field(None, min_length=1, description=(
        "Registered metrics (e.g. accuracy, mae) forming one hypervolume objective per task; "
        "null falls back to eval.metrics."))
    reference_point: list[float] | None = Field(None, description=(
        "Maximize-oriented reference point, one value per task x metric objective "
        "(minimize metrics are negated); null derives each value from that metric's "
        "worst attainable score, using the task's min_val/max_val."))

    @model_validator(mode="after")
    def check_pareto(self):
        from prompt_moose.metrics import Metric

        unknown = [name for name in self.metrics or [] if Metric.get_subclass(name, raise_error=False) is None]
        if unknown:
            raise ValueError(f"eval.pareto.metrics contains unknown metrics: {', '.join(unknown)}")
        return self


class EvalArgs(Typed):
    task_llm: Optional[LLMConfig] = Field(None, description=(
        "Evaluation task model; fields override train.task_llm. Null reuses the run's saved task model."))
    metrics: list[str] | None = Field(default_factory=lambda: ["accuracy"], min_length=1)
    prompts: list[str] | None = Field(None, min_length=1, description=(
        "Saved prompt IDs, best_macro (OPRO/GPO/TextGrad final selection) and/or final_front "
        "(EmoPrompt final Pareto front). Explicit IDs evaluate only those prompts and disable "
        "eval.pareto; null runs Pareto sampling when eval.pareto.pareto_sample_size is set, else the "
        "run's own final selection."))
    size: float | None = Field(None, gt=0, allow_inf_nan=False)
    seed: int = Field(42, ge=0)
    pareto: ParetoArgs = Field(default_factory=ParetoArgs,
                               description="Sampled prompt-group hypervolume; null pareto_sample_size disables it.")

    @model_validator(mode="after")
    def check_evaluation(self):
        if self.metrics is None:
            raise ValueError("eval.metrics must be a nonempty list of metric names; it is also the "
                             "fallback for a null eval.pareto.metrics")
        if any(not name.strip() for name in self.metrics):
            raise ValueError("metrics must be a nonempty list of names")
        if self.size is not None and self.size > 1 and not self.size.is_integer():
            raise ValueError("size must be a fraction <= 1 or an integral count")
        return self

    def pareto_metrics(self) -> list[str]:
        """Hypervolume objectives: eval.pareto.metrics, else eval.metrics."""
        return list(self.pareto.metrics if self.pareto.metrics is not None else self.metrics)


class RunArgs(Typed):
    name: str = "run"
    output_dir: str = Field("outputs/run", min_length=1)
    start_step: int = Field(1, gt=0)
    substep_delay: float = Field(1.5, ge=0)
    verbosity: int = Field(1, ge=0)
    overwrite: bool = False


class ConfigArgs(Typed):
    name: str = Field(description="Algorithm selector from the main YAML; must match the selected schema.")
    train: TrainArgs = Field(description="Algorithm-specific optimization settings; dotted flags replace individual YAML fields.")
    dataset: str = Field(description="Dataset YAML reference, relative to the main YAML.")
    prompt: str = Field(description="Prompt YAML reference, relative to the main YAML.")
    run: RunArgs = Field(default_factory=RunArgs, description="Execution and output settings; optional overrides.")
    eval: EvalArgs = Field(default_factory=EvalArgs, description="Saved-prompt evaluation selection, metrics and sampling.")
    infer: InferenceArgs = Field(default_factory=InferenceArgs, description="Inference model and input sampling settings.")

    @model_validator(mode="before")
    @classmethod
    def inherit_task_models(cls, values: Dict[str, Any]) -> Dict[str, Any]:
        """Explicit eval/infer task_llm fields override train.task_llm field by field."""
        values = dict(values)
        for section in ("infer", "eval"):
            settings: Dict[str, Any] = dict(values.get(section) or {})
            if settings.get("task_llm") is not None:
                settings["task_llm"] = {**values["train"]["task_llm"], **settings["task_llm"]}
            values[section] = settings
        return values


class DatasetArgs(Typed):
    dataset: DatasetConfig
    task_losses: dict[str, str] = Field(min_length=1)


class PromptSettings(Typed):
    prefix: str = ""
    skeleton: str = ""
    task_output_mappings: dict = Field(default_factory=dict)
    evaluation_directive: str = "Return the requested task outputs as JSON."
    task_output_formats: dict = Field(default_factory=dict)
    input_col_labels: dict = Field(default_factory=dict)
    initial_instruction: Dict[int | str, Dict[str, Any]] = Field(
        description="Instruction library: ID -> {task_name: {instructions, criteria}}.")

    @field_validator("initial_instruction", mode="before")
    @classmethod
    def check_instruction_library(cls, library: Any) -> Any:
        config_generator.validate_instruction_library(library, label="prompt.initial_instruction")
        return library


class PromptArgs(Typed):
    prompt: PromptSettings
    artifact: Optional[Dict[str, Any]] = Field(None, description=(
        "Identity metadata of a saved run prompt (prompts/prompt_<ts>_id_<id>.yaml); ignored for training."))


class RuntimeArgs(Typed):
    config: ConfigArgs
    dataset: DatasetArgs
    prompt: PromptArgs | None = None
    prompt_artifact: str | None = None
    root: Path
    main_path: Path | None = None

    def source_paths(self) -> Dict[str, Optional[str]]:
        """Absolute main/dataset/prompt config paths (``main`` is None when unknown)."""
        def resolve(reference: str) -> str:
            return str((self.root / reference).resolve())
        return {
            "main": str(self.main_path) if self.main_path is not None else None,
            "dataset": resolve(self.config.dataset),
            "prompt": resolve(self.config.prompt),
        }


def yaml_schema(schema, path):
    """Add the supported pydantic-settings YAML source, below native CLI values.

    Morphic only enables init settings by default; it has no root YAML-file
    keyword. TypedPath is for nested Typed fields, not string path references.
    String ``train/eval/infer.*_llm`` values are LLM YAML references, resolved
    relative to ``path`` and replaced by their settings before validation.
    """
    path = require_yaml_path(path)

    class LLMReferenceYamlSource(YamlConfigSettingsSource):
        def _read_files(self, files, deep_merge=False):
            return resolve_llm_references(super()._read_files(files, deep_merge), root=Path(path).resolve().parent)

    class FileSettings(schema):
        @classmethod
        def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                      dotenv_settings, file_secret_settings):
            return init_settings, LLMReferenceYamlSource(settings_cls, yaml_file=path)
    return FileSettings


def cli_aliases(schema):
    aliases = {}
    def visit(model, prefix=""):
        for key, field in model.model_fields.items():
            dotted = prefix + key
            if key == "api_key_name":
                aliases[dotted.replace("_", "-")] = (prefix + "api_key").replace("_", "-")
            annotation = field.annotation
            if isinstance(annotation, type) and issubclass(annotation, Typed):
                visit(annotation, dotted + ".")
    visit(schema)
    schema.model_config.update(cli_shortcuts=aliases, cli_kebab_case=True,
                               cli_enforce_required=False, cli_exit_on_error=True)
    return schema


class ConfigFileArgs(Typed):
    """Let the library separate the positional file from native nested flags."""
    config_path: CliPositionalArg[str]
    overrides: CliUnknownArgs
    model_config = SettingsConfigDict(cli_ignore_unknown_args=True)


def _config_schema(generator: "AlgorithmConfigGenerator") -> Type[ConfigArgs]:
    types = {"int": int, "float": float, "bool": bool, "str": str,
             "list[str]": list[str], "list[int]": list[int], "list[float]": list[float], "list[dict]": list[dict],
             "dict": dict, "path": str, "enum": str}
    defaults = generator.algo_config().train
    fields = {}
    for param in generator.runtime_params():
        if not param.key.startswith("algorithm."):
            continue
        key = param.key.removeprefix("algorithm.")
        if "." in key or key in ("name", "prompt"):
            continue
        if key.endswith("_llm"):
            typ = LLMConfig
        elif key == "cfg_prompt_ids":
            from pydantic import StrictInt, StrictStr
            typ = list[StrictInt | StrictStr]
        elif key in ("loss_batch_size", "gradient_batch_size"):
            typ = int
        else:
            typ = types[param.type]
        default = getattr(defaults, key)
        if key.endswith("_llm"):
            default = default.model_dump(mode="python")
        constraints = {}
        if param.choices:
            from typing import Literal
            typ = Literal[tuple(param.choices)]
        if key in ("steps", "batch_size", "num_candidates", "seed_population_size", "population_size"):
            constraints["gt"] = 0
        if key == "seed":
            constraints["ge"] = 0
        fields[key] = (typ | None if default is None else typ,
                       Field(default, description=param.comment, **constraints))
    training = create_model(generator.algo_name + "TrainArgs", __base__=TrainArgs, **fields)
    schema = create_model(generator.algo_name + "ConfigArgs", __base__=ConfigArgs,
                          train=(training, ...))
    return schema


def load_config_args(config_path, argv=None):
    import prompt_moose.algorithm  # noqa: F401 (register algorithm components on first use)

    path = Path(config_path).resolve()
    class Selector(Typed):
        name: str
        model_config = SettingsConfigDict(extra="ignore")
    selector = yaml_schema(Selector, path).parse_cli_args([])
    generator = config_generator.get_config_generator(selector.name)()
    schema = _config_schema(generator)
    config = cli_aliases(yaml_schema(schema, path)).parse_cli_args(resolve_llm_flags(argv or [], root=path.parent))
    if config.name not in (generator.algo_name, *generator.aliases):
        raise ValueError("name does not match the selected algorithm")
    data_path = (path.parent / config.dataset).resolve()
    dataset = yaml_schema(DatasetArgs, data_path).parse_cli_args([])
    source = dataset.dataset
    source = source.model_copy(update={
        "data_dir": str((data_path.parent / source.data_dir).resolve()),
        "path": {s: str((data_path.parent / p).resolve()) if p is not None else None
                 for s, p in source.path.items()},
    })
    dataset = dataset.model_copy(update={"dataset": source})
    prompt_path = (path.parent / config.prompt).resolve()
    prompt = yaml_schema(PromptArgs, prompt_path).parse_cli_args([])
    runtime = RuntimeArgs(config=config, dataset=dataset, prompt=prompt, root=path.parent, main_path=path)
    generator.validate_typed(runtime)
    return generator, runtime, path.parent


class _CommonTrainingHelp(TrainArgs):
    steps: int = Field(description="Number of optimization steps; CLI replaces YAML train.steps.")
    task_llm: LLMConfig


def load_command_args(argv=None, *, command: str = "train"):
    arguments: List[str] = list(sys.argv[1:] if argv is None else argv)
    if wants_help(arguments):
        schema: Type[ConfigArgs] = create_model(
            "CommonConfigHelp", __base__=ConfigArgs, train=(_CommonTrainingHelp, ...),
        )
        if len(arguments) > 0 and not arguments[0].startswith("-"):
            file = ConfigFileArgs.parse_cli_args([arg for arg in arguments if arg not in ("-h", "--help")])
            mapping: Dict[str, Any] = load_mapping(file.config_path)
            schema = _config_schema(config_generator.get_config_generator(mapping["name"])())
        show_help(
            schema=cli_aliases(schema), command=command, description=COMMANDS[command][1],
            usage=(f"moose {command} CONFIG [--FIELD VALUE ...]"
                   f"{' [--resume]' if command == 'train' else ''}\n"
                   f"       moose {command} [CONFIG] --help"),
        )
    file = ConfigFileArgs.parse_cli_args(arguments)
    return load_config_args(file.config_path, file.overrides)
