"""Config-generation machinery shared by the PromptMOO CLI.

This module owns the *common* half of the config hierarchy
(``CLI_DESIGN.md`` sec. 3.3):

* :class:`ConfigParam` — one typed parameter descriptor (dotted key, type,
  default, and a **mandatory** explanatory comment).
* :class:`AlgorithmConfigGenerator` — abstract base: the parameter schema
  (common ``run:``/``prompt:``/``dataset:``/``llm:``/``task_losses:``/
  ``output:`` blocks plus each algorithm's ``algorithm:`` block),
  YAML generation through the hand-rolled commenting emitter, schema
  validation/coercion, and the run-side ``build_algorithm`` half of the
  hierarchy.
* ``_CommentingYamlEmitter`` — hand-rolled YAML writer that attaches a
  ``#`` comment to **every** key.  ``yaml.dump`` cannot emit comments and
  generation is one-way, so round-tripping is not needed.
* ``get_config_generator`` uses fixed lazy dispatch for OPRO, TextGrad/TG,
  GPO and EmoPrompt only.

Per-algorithm subclasses are colocated in their algorithm modules. A read-only
module-path mapping resolves them lazily, avoiding circular imports without
self-registration.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from abc import abstractmethod
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral, Real
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
)

from morphic import Registry, Typed
from pydantic import Field, StrictInt, StrictStr, create_model

from .cli import common
from .config import LLM_CONFIGS
from .data_structures import Task
from .runtime_config import InferenceArgs


class GeneratedConfig(Typed):
    """Validated, algorithm-specific configuration tree with attribute access."""


class TrainingKwargs(Typed):
    """Validated shared algorithm constructor settings."""

    tasks: List[Task]
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    loss_batch_size: Optional[int] = Field(ge=1)
    gradient_batch_size: Optional[int] = Field(ge=1)
    num_task_demonstrations: int = Field(ge=0)
    num_candidates: int = Field(gt=0)
    val_size: int = Field(gt=0)
    name: str
    verbosity: int = Field(ge=0)
    substep_delay: Optional[float] = Field(ge=0)


class TemperatureKwargs(Typed):
    """Validated role temperatures; unset roles are omitted at construction."""

    task_llm_temperature: Optional[float] = Field(None, ge=0, le=2)
    optimizer_llm_temperature: Optional[float] = Field(None, ge=0, le=2)
    gradient_llm_temperature: Optional[float] = Field(None, ge=0, le=2)
    loss_llm_temperature: Optional[float] = Field(None, ge=0, le=2)


class TaskLosses(Typed):
    """Resolved metric names keyed by selected task name."""

    losses: Dict[StrictStr, StrictStr]


def _config_model(*, params: Sequence[ConfigParam], values: Dict[str, Any], name: str) -> GeneratedConfig:
    """Construct a nested Typed schema from the declared parameter descriptors."""
    field_types: Dict[str, Any] = {
        "int": int, "float": float, "bool": bool, "str": str, "path": str,
        "list[str]": List[str], "list[int]": List[int], "list[float]": List[float],
        "list[dict]": List[Dict[str, Any]], "dict": Dict[str, Any],
        "enum": str, "any": Any,
    }

    def build(*, tree: Dict[str, Any], prefix: str, model_name: str) -> Type[GeneratedConfig]:
        fields: Dict[str, Any] = {}
        for key, value in tree.items():
            dotted: str = f"{prefix}.{key}" if len(prefix) > 0 else key
            param: Optional[ConfigParam] = next((p for p in params if p.key == dotted), None)
            has_children: bool = any(p.key.startswith(dotted + ".") for p in params)
            field_type: Any
            if dotted == "task_losses":
                field_type = Dict[StrictStr, StrictStr]
            elif dotted == "algorithm.prompt.initial_instruction":
                # A task value is a string or {instructions, criteria}; its
                # structure is checked by _validate_instruction_value.
                field_type = Optional[Dict[Union[StrictInt, StrictStr], Dict[StrictStr, Union[StrictStr, Dict[StrictStr, Any]]]]]
            elif isinstance(value, dict) and has_children:
                field_type = build(tree=value, prefix=dotted, model_name=model_name + key.title())
            elif param is not None:
                field_type = Literal[tuple(param.choices)] if param.choices is not None else field_types[param.type]
                if value is None:
                    field_type = Optional[field_type]
            else:
                field_type = type(value)
            constraints: Dict[str, Any] = {}
            if key in ("steps", "batch_size", "num_candidates", "population_size", "seed_population_size"):
                constraints["gt"] = 0
            fields[key] = (field_type, Field(value, **constraints))
        return create_model(model_name, __base__=GeneratedConfig, **fields)

    model: Type[GeneratedConfig] = build(tree=values, prefix="", model_name=name)
    return model(**values)

__all__ = [
    "ALGORITHM_GENERATORS",
    "AlgorithmConfigGenerator",
    "COMMON_CONFIG_PARAMS",
    "ConfigParam",
    "GeneratedConfig",
    "TrainingKwargs",
    "TemperatureKwargs",
    "TaskLosses",
    "DefaultDataset",
    "MORPHIC_CLI_CONTRACT",
    "RunConfigContext",
    # Back-compat alias: pre-Step-1 algorithm modules import ``RunContext``.
    "RunContext",
    "get_config_generator",
    "prompt_config",
    "generate_prompt_config",
]


#: Executable public CLI contract; file references are hydrated before native parsing.
MORPHIC_CLI_CONTRACT: str = (
    "main.yaml --train.steps 5 "
    "--eval.metrics '[\"accuracy\"]' --run.output-dir outputs/run"
)


# ---------------------------------------------------------------------------
# ConfigParam
# ---------------------------------------------------------------------------

VALID_TYPES = (
    "int",
    "float",
    "bool",
    "str",
    "list[str]",
    "list[int]",
    "list[float]",
    "list[dict]",
    "dict",
    "path",
    "enum",
    "any",
)

_TRUE_STRINGS = {"true", "yes", "1", "on"}
_FALSE_STRINGS = {"false", "no", "0", "off"}


@dataclass(frozen=True)
class ConfigParam:
    """One parameter of the generated configuration.

    Attributes:
        key: Dotted path into the config tree, e.g. ``llm.task_model.name``.
        type: One of ``"int" | "float" | "bool" | "str" | "list[str]" |
            "list[dict]" | "dict" | "path" | "enum" | "any"``.
        default: The algorithm-specific default emitted by
            ``generate(... --default)``.
        comment: **Required** — the purpose of the parameter.  The
            commenting emitter guarantees every key in the emitted YAML
            carries one.
        choices: Allowed values for ``type="enum"``.
        required: When true, the value must be supplied (override or YAML)
            and cannot be ``null``.
        coerce: Optional custom ``str -> value`` converter for CLI
            overrides; wins over the built-in per-type parsing.
    """

    key: str
    type: str
    default: Any
    comment: str
    choices: Optional[List[Any]] = None
    required: bool = False
    coerce: Optional[Callable[[str], Any]] = None

    def __post_init__(self) -> None:
        if self.type not in VALID_TYPES:
            raise ValueError(
                f"ConfigParam {self.key!r}: unknown type {self.type!r}; "
                f"expected one of {VALID_TYPES}."
            )
        if not self.comment or not self.comment.strip():
            raise ValueError(
                f"ConfigParam {self.key!r}: a non-empty comment is required "
                "— every emitted parameter must explain its purpose."
            )
        if self.type == "enum" and not self.choices:
            raise ValueError(
                f"ConfigParam {self.key!r}: type 'enum' requires choices."
            )


# ---------------------------------------------------------------------------
# DefaultDataset — generation-time placeholder for the run-time Dataset
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DefaultDataset:
    """Minimal facts about the (presumptive) dataset used at generation time.

    The generator does not need the real :class:`~prompt_moose.data_input.Dataset`
    — only the pieces that seed the emitted defaults (name, task names, and
    per-task metrics).  ``run`` resolves the actual registered dataset later.
    """

    name: str = "my_dataset"
    tasks: Tuple[str, ...] = ("target",)
    default_metric: str = "accuracy"
    train_size: Optional[int] = None
    test_size: Optional[int] = None


# ---------------------------------------------------------------------------
# Common parameter schema (CLI_DESIGN.md sec. 4.1)
# ---------------------------------------------------------------------------
# Ordered: the emitter renders sections in declaration order and keys within
# a section in first-declaration order.  ``llm:`` per-role defaults mirror the
# DeepSeek entry of ``LLM_CONFIGS`` in ``src/prompt_moose/config.py``.

_ROLES = ("task_model", "optimizer_model", "gradient_model", "loss_model")

#: LLM family whose registered config supplies every emitted ``llm.*``
#: value.  ``LLM_CONFIGS`` in ``config.py`` is the **single source of
#: truth** — this module duplicates none of its tables.  Only ``api_base``
#: and ``endpoint_env_vars`` are NOT defaulted here: they are user-supplied.
_BUILTIN_FAMILY = "DeepSeek"


def _role_params(
    role: str, entry: Optional[Dict[str, Any]] = None
) -> List[ConfigParam]:
    """Per-role ``llm.<role>.*`` defaults, derived from ``LLM_CONFIGS``.

    Model id, caps, budget, concurrency, and pricing come straight from
    ``config.py::LLM_CONFIGS[_BUILTIN_FAMILY][role]`` — the single source
    of truth; ``entry`` is only injectable for tests.
    """
    if entry is None:
        entry = LLM_CONFIGS[_BUILTIN_FAMILY][role]
    short = role[: -len("_model")]
    return [
        ConfigParam(
            key=f"llm.{role}.name",
            type="str",
            default=entry["name"],
            comment=f"Model id for the {short} role.",
        ),
        ConfigParam(
            key=f"llm.{role}.max_calls_5h",
            type="int",
            default=entry["max_calls_5h"],
            comment="Per-endpoint call cap per 5 hours.",
        ),
        ConfigParam(
            key=f"llm.{role}.max_calls_1w",
            type="int",
            default=entry["max_calls_1w"],
            comment="Per-endpoint call cap per week.",
        ),
        ConfigParam(
            key=f"llm.{role}.budget_5h_usd",
            type="float",
            default=entry["budget_5h_usd"],
            comment="Per-endpoint spend cap (USD) per 5 hours.",
        ),
        ConfigParam(
            key=f"llm.{role}.max_concurrent",
            type="int",
            default=entry["max_concurrent"],
            comment="Max concurrent calls per endpoint.",
        ),
        ConfigParam(
            key=f"llm.{role}.input_cost_per_token",
            type="float",
            default=entry["input_cost_per_token"],
            comment="USD per input token (registered with litellm for "
            "cost tracking).",
        ),
        ConfigParam(
            key=f"llm.{role}.output_cost_per_token",
            type="float",
            default=entry["output_cost_per_token"],
            comment="USD per output token.",
        ),
    ]


def _build_common_params() -> List[ConfigParam]:
    params: List[ConfigParam] = [
        # ---- meta ----
        ConfigParam(
            key="config_version",
            type="int",
            default=1,
            comment="Config schema version; bumped by the CLI when "
            "parameters change.",
        ),
        ConfigParam(
            key="algo_name",
            type="str",
            default="<algo>",
            comment="Algorithm to run (registry name: opro | gpo | textgrad "
            "| pe2 | evo_prompt | emoprompt | cople | gepa).",
        ),
    ]

    # ---- run: ----
    params.extend(
        [
            ConfigParam(
                key="run.name",
                type="str",
                default="<algo>_<dataset>_run",
                comment="Run label; used in the output directory name and "
                "run_summary.json.  Set via -run_name at generation time.",
            ),
            ConfigParam(
                key="run.steps",
                type="int",
                default=8,
                comment="Number of optimization steps after step-0 "
                "initial prompt registration.",
            ),
            ConfigParam(
                key="run.batch_size",
                type="int",
                default=32,
                comment="Training samples drawn per step for loss/fitness "
                "computation.",
            ),
            ConfigParam(
                key="run.loss_batch_size",
                type="any",
                default=None,
                comment="Samples per loss computation; null = batch_size. "
                "TextGrad forces 1 (per-instance SGD).",
            ),
            ConfigParam(
                key="run.gradient_batch_size",
                type="any",
                default=None,
                comment="Samples per gradient computation; null = "
                "batch_size.  TextGrad forces 1.",
            ),
            ConfigParam(
                key="run.val_size",
                type="int",
                default=100,
                comment="Rows of the fixed validation set (seeded dataset "
                "val split) used to compare prompts; never used for training. "
                "Training batches change every step.",
            ),
            ConfigParam(
                key="run.start_step",
                type="int",
                default=1,
                comment="Resume a run from this step (crash recovery); "
                "1 = fresh run.",
            ),
            ConfigParam(
                key="run.num_task_demonstrations",
                type="int",
                default=0,
                comment="Exemplar samples injected into the optimizer "
                "meta-prompt (algorithm-dependent; OPRO/GPO paper: 3).",
            ),
            ConfigParam(
                key="run.num_candidates",
                type="int",
                default=1,
                comment="Candidate prompts generated per step "
                "(algorithm-dependent; OPRO/GPO paper: 8).",
            ),
            ConfigParam(
                key="run.substep_delay",
                type="any",
                default=1.5,
                comment="Seconds to pause between pipeline substeps (API "
                "rate smoothing).",
            ),
            ConfigParam(
                key="run.verbosity",
                type="int",
                default=1,
                comment="Logging detail 0..3 (>=3 suppresses litellm noise).",
            ),
        ]
    )

    # ---- prompt: ----
    params.extend(
        [
            ConfigParam(
                key="prompt.initial_prompt",
                type="any",
                default=None,
                comment="Starting prompt for single-prompt algorithms "
                "(OPRO, GPO, TextGrad, PE2, COPLE).  null = derive from the "
                "dataset (Task.task_instruction + dataset skeleton).  A "
                "{task_name: instruction} dict overrides instructions; a "
                "string path loads that dict from a .yaml/.json file.",
            ),
            ConfigParam(
                key="prompt.initial_prompts",
                type="list[dict]",
                default=None,
                comment="Seed population for population-based algorithms "
                "(EmoPrompt, EvoPrompt).  null = cycle "
                "seed_population_size seeds from the dataset's "
                "seed_prompts ClassVar.  A list sets the seeds explicitly, "
                "one {task_name: instruction} map (or file path) per member.",
            ),
            ConfigParam(
                key="prompt.seed_population_size",
                type="int",
                default=5,
                comment="How many dataset-seed prompts to materialize when "
                "initial_prompts is null (EmoPrompt's initial pool size).",
            ),
        ]
    )

    # ---- dataset: ----
    params.extend(
        [
            ConfigParam(
                key="dataset.name",
                type="str",
                default="my_dataset",
                comment="Editable dataset identifier; no dataset registration or preset lookup.",
            ),
            ConfigParam(
                key="dataset.data_dir",
                type="path",
                default="expt",
                comment="Parent directory containing <Name>/<Name>-train"
                ".parquet and <Name>/<Name>-test.parquet.",
            ),
            ConfigParam(
                key="dataset.tasks",
                type="list[str]",
                default=[],
                comment="Task subset to optimize (e.g. [anger, fear]); empty "
                "= every task in the dataset.",
            ),
            ConfigParam(
                key="dataset.train_size",
                type="any",
                default=None,
                comment="Training samples used (deterministic shuffle then "
                "head).  null = the dataset's ClassVar default.",
            ),
            ConfigParam(
                key="dataset.test_size",
                type="any",
                default=None,
                comment="Test samples used (same deterministic shuffle).  "
                "null = the dataset's ClassVar default.",
            ),
            ConfigParam(
                key="dataset.seed",
                type="int",
                default=42,
                comment="Seed for the deterministic train/test shuffle.",
            ),
        ]
    )

    # ---- llm: ----
    params.extend(
        [
            ConfigParam(
                key="llm.family",
                type="str",
                default="DeepSeek",
                comment="LLM_CONFIGS fallback key (e.g. DeepSeek).  Ignored "
                "when family_config is present.",
            ),
            ConfigParam(
                key="llm.family_config",
                type="dict",
                default={},
                comment="Inline family config (like gpt_family_configs in "
                "expt/run_demo.py).  Takes precedence over `family` and is "
                "passed straight through to AlgorithmBuilder("
                "llm_family_config=...); delete this block to use `family`.",
            ),
            ConfigParam(
                key="llm.family_config.api_base",
                type="str",
                default=None,
                comment="REQUIRED (user-supplied): OpenAI-compatible API "
                "base shared by all endpoints of this family.  null = fill "
                "in; delete this block to use llm.family instead.",
            ),
            ConfigParam(
                key="llm.family_config.load_balancing",
                type="str",
                default=LLM_CONFIGS[_BUILTIN_FAMILY]["load_balancing"],
                comment="Endpoint pool balancing strategy (RoundRobin | ...).",
            ),
            ConfigParam(
                key="llm.family_config.endpoint_env_vars",
                type="list[str]",
                default=None,
                comment="REQUIRED (user-supplied): env var names holding "
                "per-endpoint API keys for the pool.  null = fill in; "
                "delete this block to use llm.family instead.",
            ),
            ConfigParam(
                key="llm.family_config.reasoning",
                type="bool",
                default=LLM_CONFIGS[_BUILTIN_FAMILY]["reasoning"],
                comment="Whether the family uses extended-thinking prompt "
                "suffixes.",
            ),
        ]
    )
    for _role in _ROLES:
        params.append(
            ConfigParam(
                key=f"llm.{_role}",
                type="dict",
                default={},
                comment=(
                    f"Per-role config for {_role[: -len('_model')]} "
                    "LLM calls (not every algorithm uses every role)."
                ),
            )
        )
        params.extend(_role_params(_role))
    params.extend(
        [
            ConfigParam(
                key="llm.temperatures",
                type="dict",
                default={},
                comment="Per-role sampling temperatures (algorithm paper "
                "defaults; OPRO/GPO/EmoPrompt: 0.0/1.0, TextGrad: "
                "0.1/0.7/0.7/0.7).",
            ),
            ConfigParam(
                key="llm.temperatures.task",
                type="float",
                default=0.1,
                comment="Task LLM: low temperature for deterministic "
                "scoring and predictions.",
            ),
            ConfigParam(
                key="llm.temperatures.optimizer",
                type="float",
                default=0.7,
                comment="Optimizer LLM: higher temperature for creative "
                "prompt rewriting.",
            ),
            ConfigParam(
                key="llm.temperatures.gradient",
                type="float",
                default=0.7,
                comment="Gradient LLM: higher temperature for diverse "
                "critique phrasing.",
            ),
            ConfigParam(
                key="llm.temperatures.loss",
                type="float",
                default=0.7,
                comment="Loss LLM: feedback phrasing.",
            ),
            ConfigParam(
                key="llm.timeouts",
                type="dict",
                default={},
                comment="Per-role request timeouts in seconds.",
            ),
            ConfigParam(
                key="llm.timeouts.task",
                type="float",
                default=60,
                comment="Task LLM timeout (fast model, short answers).",
            ),
            ConfigParam(
                key="llm.timeouts.optimizer",
                type="float",
                default=600,
                comment="Optimizer LLM timeout (long generations).",
            ),
            ConfigParam(
                key="llm.timeouts.gradient",
                type="float",
                default=600,
                comment="Gradient LLM timeout (long critiques).",
            ),
            ConfigParam(
                key="llm.timeouts.loss",
                type="float",
                default=60,
                comment="Loss LLM timeout (feedback summaries).",
            ),
            ConfigParam(
                key="llm.max_tokens",
                type="dict",
                default={},
                comment="Per-role response token caps.",
            ),
            ConfigParam(
                key="llm.max_tokens.task",
                type="int",
                default=256,
                comment="Task LLM answer cap (single score/label per sample).",
            ),
            ConfigParam(
                key="llm.max_tokens.optimizer",
                type="int",
                default=16384,
                comment="Optimizer LLM cap (rewritten prompts).",
            ),
            ConfigParam(
                key="llm.max_tokens.gradient",
                type="int",
                default=8192,
                comment="Gradient LLM cap (critiques).",
            ),
            ConfigParam(
                key="llm.max_tokens.loss",
                type="int",
                default=1024,
                comment="Loss LLM cap (feedback summaries).",
            ),
            ConfigParam(
                key="llm.limits",
                type="dict",
                default={},
                comment="Shared limits across all role pools of this run.",
            ),
            ConfigParam(
                key="llm.limits.max_parallel_calls",
                type="int",
                default=20,
                comment="Max concurrent calls across all pools.",
            ),
            ConfigParam(
                key="llm.limits.max_rpm",
                type="int",
                default=1000,
                comment="Requests per minute across all pools.",
            ),
            ConfigParam(
                key="llm.limits.max_input_tpm",
                type="int",
                default=10_000_000,
                comment="Input tokens per minute across all pools.",
            ),
            ConfigParam(
                key="llm.limits.max_output_tpm",
                type="int",
                default=1_000_000,
                comment="Output tokens per minute across all pools.",
            ),
            ConfigParam(
                key="llm.retry",
                type="dict",
                default={},
                comment="Retry policy for failed/limited calls.",
            ),
            ConfigParam(
                key="llm.retry.num_retries",
                type="int",
                default=10,
                comment="Retry attempts per failed call.",
            ),
            ConfigParam(
                key="llm.retry.algorithm",
                type="str",
                default="Fibonacci",
                comment="Backoff schedule name (Fibonacci | ...).",
            ),
            ConfigParam(
                key="llm.retry.wait",
                type="float",
                default=2.0,
                comment="Base wait seconds between retries.",
            ),
            ConfigParam(
                key="llm.retry.jitter",
                type="float",
                default=0.7,
                comment="Random jitter factor applied to the wait.",
            ),
        ]
    )

    # ---- task_losses: ----
    params.append(
        ConfigParam(
            key="task_losses",
            type="dict",
            default={},
            comment="Task -> metric registry name (accuracy | f1 | "
            "precision | recall | mae | offby1 | offby2 | offby3 | spearman "
            "| kendall | pearson | lce).  Entries for tasks not in the "
            "selected dataset.tasks are dropped at run time; a selected "
            "task without an entry here falls back to the dataset's "
            "task_losses ClassVar.",
        )
    )
    for _task in DefaultDataset.tasks:
        params.append(
            ConfigParam(
                key=f"task_losses.{_task}",
                type="str",
                default=DefaultDataset.default_metric,
                comment=f"Metric used as the numeric loss/fitness for the "
                f"`{_task}` task.",
            )
        )

    # ---- output: ----
    params.extend(
        [
            ConfigParam(
                key="output.dir",
                type="path",
                default="",
                comment="Run directory (run_summary.json, run_logs/, "
                "prompts/, AGENTS.md).  Defaults to "
                "outputs/<run.name> at generation time.",
            ),
            ConfigParam(
                key="output.overwrite",
                type="bool",
                default=True,
                comment="Delete and recreate `dir` if it already exists.",
            ),
        ]
    )

    return params


COMMON_CONFIG_PARAMS: List[ConfigParam] = _build_common_params()


# ---------------------------------------------------------------------------
# Helper: nested dict materialization / overrides / flattening
# ---------------------------------------------------------------------------


def _deep_set(target: dict, dotted_key: str, value: Any) -> None:
    """Set ``target``'s value at a dotted path, creating containers on the way.

    Existing dict children are preserved (the common blocks materialize
    container keys with ``{}`` before their children.)
    """
    parts = dotted_key.split(".")
    node = target
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            child = {}
            node[part] = child
        node = child
    node[parts[-1]] = value


def _flatten(mapping: dict, prefix: str = "") -> Dict[str, Any]:
    """Flatten a nested config tree into a ``dotted_key -> value`` dict.

    Sequences are treated as leaf values (their elements cannot be addressed
    individually by the schema).
    """
    flat: Dict[str, Any] = {}
    for key, value in mapping.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict) and str(key) != "initial_instruction":
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


def _seed_count(algorithm) -> Any:
    """EmoPrompt seed count: explicit seed_population_size, else population_size."""
    get = algorithm.get if isinstance(algorithm, dict) else lambda key, default=None: getattr(algorithm, key, default)
    count = get("seed_population_size", None)
    return get("population_size", 1) if count is None else count


def _select_instruction_maps(algorithm, task_names, algo_name):
    """Validate the library and persist selection without replacing its source."""
    prompt = algorithm.get("prompt", {})
    if "initial_instruction" in prompt and "initial_instructions" in prompt:
        raise ValueError("Specify only one of initial_instruction and legacy initial_instructions")
    if "initial_instruction" not in prompt:
        if algorithm.get("cfg_prompt_ids") is not None:
            raise ValueError("algorithm.cfg_prompt_ids requires prompt.initial_instruction")
        return prompt.get("initial_instructions")
    library = prompt["initial_instruction"]
    validate_instruction_library(library, label="algorithm.prompt.initial_instruction", task_names=task_names)
    count = _seed_count(algorithm) if algo_name == "emoprompt" else 1
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("algorithm.seed_population_size must be a positive integer")
    selected = algorithm.get("cfg_prompt_ids")
    if selected is None:
        selected = list(library)[:min(len(library), count)]
    if not isinstance(selected, list) or any(isinstance(i, bool) or not isinstance(i, (int, str)) for i in selected):
        raise ValueError("algorithm.cfg_prompt_ids must be a list of instruction IDs")
    if len(set(selected)) != len(selected):
        raise ValueError("algorithm.cfg_prompt_ids must contain distinct IDs; seeds are not repeated")
    unknown = [i for i in selected if i not in library]
    if unknown:
        raise ValueError(f"algorithm.cfg_prompt_ids: unknown instruction ID(s): {unknown}; available IDs: {list(library)}")
    if len(selected) != count:
        requirement = f"seed_population_size={count}" if algo_name == "emoprompt" else f"{algo_name} requires exactly one selected ID"
        raise ValueError(f"algorithm.cfg_prompt_ids: selected {len(selected)} ID(s), expected exactly {count} ({requirement}); available IDs: {list(library)}; seeds are not repeated")
    algorithm["cfg_prompt_ids"] = list(selected)
    return [copy.deepcopy(library[i]) for i in selected]


def validate_instruction_library(
    library: Any, *, label: str, task_names: Optional[List[str]] = None,
) -> None:
    """Validate a prompt library: ``{instruction_id: {task_name: {instructions, criteria}}}``.

    IDs are nonnegative integers (seed keys) or saved six-character hash IDs.
    Every task value must use the structured schema; plain strings are
    rejected. When ``task_names`` is given, each entry must cover exactly
    those tasks.
    """
    if not isinstance(library, dict) or len(library) == 0:
        raise ValueError(
            f"{label}: expected a nonempty mapping of instruction IDs to "
            f"{{task_name: {{instructions, criteria}}}} dictionaries; got {library!r}"
        )
    for instruction_id, instructions in library.items():
        if not (type(instruction_id) is int and instruction_id >= 0):
            from .prompt_artifacts import validate_prompt_id
            try:
                validate_prompt_id(instruction_id)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
        where: str = f"{label}[{instruction_id}]"
        if not isinstance(instructions, dict) or len(instructions) == 0:
            raise ValueError(f"{where}: expected a nonempty task instruction dictionary; got {instructions!r}")
        if task_names is not None:
            _validate_instruction_maps(instructions, task_names, where, structured=True)
            continue
        for task_name, value in instructions.items():
            _validate_instruction_value(value=value, where=f"{where}[{task_name}]", structured=True)


def _validate_instruction_maps(
    maps: Any, task_names: List[str], label: str, allow_multiple: bool = False,
    structured: bool = False,
) -> None:
    """Require every selected task to have an instruction entry.

    ``maps`` is either a single ``{task_name: instruction}`` dict or a list of
    such dicts (one seed each).  ``allow_multiple`` gates lists longer than
    one; only EmoPrompt passes ``True``.  ``structured`` requires every
    instruction to be ``{instructions, criteria}`` (prompt libraries).  Errors
    name the exact missing/unexpected tasks and the seed index for lists.
    """
    if isinstance(maps, dict):
        maps = [maps]
    if not isinstance(maps, list) or not all(isinstance(m, dict) for m in maps):
        raise ValueError(
            f"{label}: expected a single {{task_name: instruction}} map or a "
            f"list of maps; got {maps!r}"
        )
    if not maps:
        raise ValueError(f"{label}: at least one instruction map is required")
    if len(maps) > 1 and not allow_multiple:
        raise ValueError(
            f"{label}: multiple instruction maps are only valid for EmoPrompt; "
            f"keep a single map"
        )
    for index, instruction_map in enumerate(maps):
        where = f"{label}[{index}]" if len(maps) > 1 else label
        missing = [t for t in task_names if t not in instruction_map]
        unexpected = sorted(set(instruction_map) - set(task_names))
        problems = []
        if missing:
            problems.append(f"missing instruction for task(s): {', '.join(missing)}")
        if unexpected:
            problems.append(f"unexpected task(s): {', '.join(unexpected)}")
        if problems:
            raise ValueError(f"{where}: " + "; ".join(problems))
        for task_name, value in instruction_map.items():
            _validate_instruction_value(value=value, where=f"{where}[{task_name}]", structured=structured)


_INSTRUCTION_VALUE_KEYS: Tuple[str, ...] = ("instructions", "criteria")


def _validate_instruction_value(*, value: Any, where: str, structured: bool = False) -> None:
    """Require a task instruction to be ``{instructions, criteria}`` (or a string when not ``structured``).

    Prompt libraries (``initial_instruction``) are ``structured``: plain strings
    are rejected and ``criteria`` is required, mapping label -> description
    (string or null). Labels may be a subset; missing ones fall back to the
    output spec, then null. Whether the labels belong to the task's frozen
    label set is checked once the dataset specs are known
    (``PromptTemplate.with_resolved_criteria``).
    """
    if isinstance(value, str) and not structured:
        return
    required: str = "" if structured else " ('criteria' optional)"
    if not isinstance(value, dict):
        raise ValueError(
            f"{where}: expected a mapping with keys {list(_INSTRUCTION_VALUE_KEYS)}{required}; "
            f"got {type(value).__name__}: {value!r}. Plain-string instructions are not supported; "
            f"use {{instructions: <text>, criteria: {{<label>: <description or null>}}}}"
        )
    unexpected: List[str] = [str(key) for key in value if key not in _INSTRUCTION_VALUE_KEYS]
    missing: List[str] = [key for key in _INSTRUCTION_VALUE_KEYS
                          if key not in value and (structured or key == "instructions")]
    if len(unexpected) > 0 or len(missing) > 0:
        raise ValueError(
            f"{where}: expected keys {list(_INSTRUCTION_VALUE_KEYS)}{required}; "
            f"got {list(value.keys())}"
        )
    if not isinstance(value["instructions"], str) or len(value["instructions"].strip()) == 0:
        raise ValueError(f"{where}.instructions: expected a non-empty string; got {value['instructions']!r}")
    if "criteria" not in value:
        return
    criteria: Any = value["criteria"]
    if not isinstance(criteria, dict):
        raise ValueError(f"{where}.criteria: expected a mapping of label -> description; got {criteria!r}")
    for label, description in criteria.items():
        if not isinstance(label, str):
            raise ValueError(f"{where}.criteria: label {label!r} must be a string (quote numeric labels)")
        if description is not None and not isinstance(description, str):
            raise ValueError(
                f"{where}.criteria[{label}]: expected a string or null; got {description!r}"
            )


# ---------------------------------------------------------------------------
# RunConfigContext — the materialized inputs build_algorithm consumes
# ---------------------------------------------------------------------------


@dataclass
class RunConfigContext:
    """Everything ``build_algorithm`` needs that comes from the run-time
    environment rather than the YAML config (CLI_DESIGN.md sec. 3.4).

    Attributes:
        builder: The :class:`~prompt_moose.algo_builder.AlgorithmBuilder`
            instance the runner created.
        llms: Role-keyed LLM pools from ``builder.build_llms(...)``
            (keys ``task_model``/``optimizer_model``/``gradient_model``/
            ``loss_model``, as in ``expt/run_demo.py``).
        tasks: Selected :class:`~prompt_moose.data_structures.Task` list.
        dataset: The resolved dataset instance (already ``setup()`` by the
            runner).
        initial_prompt: The single starting
            :class:`~prompt_moose.prompt_template.PromptTemplate`.
        initial_prompts: Seed population (list of prompt templates) for
            population-based algorithms; empty when unused.
    """

    builder: Any
    llms: Dict[str, Any]
    tasks: List[Any]
    dataset: Any
    initial_prompt: Optional[Any] = None
    initial_prompts: Optional[List[Any]] = None

    def role(self, name: str) -> Any:
        """Shortcut: ``ctx.role("task")`` -> ``ctx.llms["task_model"]``."""
        return self.llms[f"{name}_model"]


#: Back-compat alias for algorithm modules that import ``RunContext``.
RunContext = RunConfigContext


# ---------------------------------------------------------------------------
# AlgorithmConfigGenerator
# ---------------------------------------------------------------------------


class AlgorithmConfigGenerator(Typed, Registry):
    """Abstract base of the config hierarchy (CLI_DESIGN.md sec. 3.3).

    Subclasses declare the ``algorithm:`` parameter block (an ordered
    :class:`ConfigParam` list), per-algorithm paper defaults that override
    the common blocks, and the ``build_algorithm`` constructor wiring.
    Supported subclasses are selected through the fixed lazy module mapping.
    """

    #: CLI/registry name, e.g. ``"opro"`` — also written as ``algo_name``.
    algo_name: ClassVar[str] = ""
    #: Extra accepted spellings (e.g. TextGrad's ``("text-g",)``).
    aliases: ClassVar[Tuple[str, ...]] = ()
    #: Ordered schema = ``COMMON_CONFIG_PARAMS`` + the algorithm block.
    params: ClassVar[List[ConfigParam]] = []
    #: Algorithm paper temperatures for ``llm.temperatures``.
    temperature_defaults: ClassVar[Dict[str, Optional[float]]] = {
        "task": 0.1,
        "optimizer": 0.7,
        "gradient": 0.7,
        "loss": 0.7,
    }
    #: Defaults replacing the common ``run:`` block values.
    run_defaults: ClassVar[Dict[str, Any]] = {}
    #: Title printed in the ``algorithm:`` section header.
    algorithm_title: ClassVar[str] = ""
    #: Dataset facts assumed at generation time.
    dataset_info: ClassVar[DefaultDataset] = DefaultDataset()
    #: Human-readable tag embedded in the emitted header (e.g. the paper).
    description: ClassVar[str] = ""
    #: Which LLM roles the algorithm's constructor takes.
    llm_roles: ClassVar[Tuple[str, ...]] = ("task", "optimizer")

    # ------------------------------------------------------------------
    # Schema helpers
    # ------------------------------------------------------------------

    @classmethod
    def get_param(cls, key: str) -> Optional[ConfigParam]:
        for param in cls.params:
            if param.key == key:
                return param
        return None

    @classmethod
    def schema_keys(cls) -> Dict[str, ConfigParam]:
        """``dotted_key -> ConfigParam`` map (deduplicated by last
        declaration)."""
        schema: Dict[str, ConfigParam] = {}
        for param in cls.params:
            if param.key not in schema:
                schema[param.key] = param
        return schema

    @classmethod
    def _build_algorithm_params(cls) -> List[ConfigParam]:
        raise NotImplementedError(
            f"{cls.__name__} must define its algorithm parameter block: "
            "declare params = list(COMMON_CONFIG_PARAMS) + [...] in the "
            "class body."
        )

    # ------------------------------------------------------------------
    # Default config
    # ------------------------------------------------------------------
    @classmethod
    def _default_values(cls) -> Dict[str, Any]:
        """Resolved default for every schema key, common overrides applied.

        Placeholders ``<algo>``/``<dataset>`` are substituted with the
        generator's ``algo_name`` and the default dataset name.
        """
        dataset = cls.dataset_info
        defaults: Dict[str, Any] = {}

        for param in COMMON_CONFIG_PARAMS:
            value = copy.deepcopy(param.default)

            if param.key == "algo_name":
                value = cls.algo_name
            elif param.key == "run.name":
                value = f"{cls.algo_name}_{dataset.name}_run"
            elif param.key == "dataset.name":
                value = dataset.name
            elif param.key == "dataset.train_size":
                value = dataset.train_size
            elif param.key == "dataset.test_size":
                value = dataset.test_size
            elif param.key == "output.dir":
                value = ""
            elif param.key.startswith("llm.temperatures."):
                role = param.key.rsplit(".", 1)[-1]
                value = cls.temperature_defaults.get(role, param.default)

            defaults[param.key] = value

        # run: block overrides (num_candidates, num_task_demonstrations...)
        for key, value in cls.run_defaults.items():
            defaults[f"run.{key}"] = copy.deepcopy(value)

        # algorithm block defaults come from the subclass params list
        for param in cls.params:
            if param.key.startswith("algorithm.") and param.key not in defaults:
                defaults[param.key] = copy.deepcopy(param.default)

        return defaults

    @classmethod
    def default_config(
        cls,
        *,
        run_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
    ) -> GeneratedConfig:
        """Materialize a validated, attribute-accessible default config tree.

        Args:
            run_name: Value for ``run.name`` (the CLI's ``-run_name``);
                ``output.dir`` follows it as ``outputs/<run_name>``.
            dataset_name: Value for ``dataset.name``; also used in the
                default ``run.name``.
        """
        raw_values: Dict[str, Any] = {}
        values = cls._default_values()
        if dataset_name:
            values["dataset.name"] = dataset_name
            values["run.name"] = f"{cls.algo_name}_{dataset_name}_run"
        if run_name:
            values["run.name"] = run_name
        values["output.dir"] = os.path.join("outputs", values["run.name"])

        for param in cls.params:
            _deep_set(raw_values, param.key, copy.deepcopy(values[param.key]))

        return cls._finalize_defaults(_config_model(
            params=cls.params, values=raw_values,
            name=cls.algo_name.title() + "DefaultConfig"))

    @classmethod
    def _finalize_defaults(cls, config: Union[GeneratedConfig, common.RuntimeArgs]) -> GeneratedConfig:
        """Post-processing hook for the generated defaults.

        The base implementation is a no-op; subclasses may override.
        """
        if isinstance(config, common.RuntimeArgs):
            raise TypeError("Default finalization requires GeneratedConfig")
        return config

    # ------------------------------------------------------------------
    # CLI override coercion
    # ------------------------------------------------------------------

    @classmethod
    def coerce_value(cls, param: ConfigParam, raw: Any) -> Any:
        """Coerce an override value (CLI string or native YAML value) to the
        parameter's declared type.  Raises ``ValueError`` with the parameter
        key for anything unparseable."""
        # Custom converter first (typ. already validated).
        if param.coerce is not None and isinstance(raw, str):
            try:
                return param.coerce(raw)
            except Exception as exc:
                raise ValueError(
                    f"Invalid value for {param.key!r}: {raw!r} ({exc})"
                ) from exc

        if raw is None:
            if param.required:
                raise ValueError(
                    f"Parameter {param.key!r} is required and cannot be null."
                )
            return None

        if param.type == "any":
            if isinstance(raw, str):
                text = raw.strip()
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    return raw
            return raw
        if param.type == "path":
            return raw if isinstance(raw, str) else os.fspath(raw)

        if isinstance(raw, str):
            text = raw.strip()
            if param.type == "bool":
                if text.lower() in _TRUE_STRINGS:
                    return True
                if text.lower() in _FALSE_STRINGS:
                    return False
                raise ValueError(
                    f"Invalid bool for {param.key!r}: {raw!r} "
                    "(use true/false)."
                )
            if param.type == "int":
                try:
                    return int(text)
                except ValueError:
                    raise ValueError(
                        f"Invalid int for {param.key!r}: {raw!r}."
                    ) from None
            if param.type == "float":
                try:
                    return float(text)
                except ValueError:
                    raise ValueError(
                        f"Invalid float for {param.key!r}: {raw!r}."
                    ) from None
            if param.type == "enum":
                if text not in {str(c) for c in (param.choices or [])}:
                    raise ValueError(
                        f"Invalid choice for {param.key!r}: {raw!r}; "
                        f"expected one of {param.choices}."
                    )
                return text
            if param.type == "list[str]":
                return [piece.strip() for piece in text.split(",") if piece.strip()]
            if param.type in ("dict", "list[dict]", "list[int]", "list[float]"):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError:
                    raise ValueError(
                        f"Invalid JSON for {param.key!r}: {raw!r}."
                    ) from None
                if param.type == "list[dict]" and isinstance(parsed, dict):
                    return [parsed]
                return cls._validate_native(param, parsed)
            if param.type == "str":
                return raw
        # Native (non-string) values from YAML / programmatic overrides.
        return cls._validate_native(param, raw)

    @classmethod
    def _validate_native(cls, param: ConfigParam, value: Any) -> Any:
        if param.type == "any":
            return value
        if param.type == "path":
            if not isinstance(value, (str, os.PathLike)):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "dict":
            if not isinstance(value, dict):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "int":
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "float":
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "bool":
            if not isinstance(value, bool):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "str":
            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "list[str]":
            if not isinstance(value, list) or not all(
                isinstance(v, str) for v in value
            ):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "list[int]":
            if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in value):
                raise ValueError(f"Invalid value for {param.key!r}: {value!r}; expected list[int].")
            return value
        if param.type == "list[float]":
            if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, Real) for v in value):
                raise ValueError(f"Invalid value for {param.key!r}: {value!r}; expected list[float].")
            return [float(v) for v in value]
        if param.type == "list[dict]":
            if isinstance(value, dict):
                value = [value]
            if not isinstance(value, list) or not all(
                isinstance(v, dict) for v in value
            ):
                raise ValueError(
                    f"Invalid value for {param.key!r}: {value!r}; "
                    f"expected {param.type}."
                )
            return value
        if param.type == "enum":
            if value not in (param.choices or []):
                raise ValueError(
                    f"Invalid choice for {param.key!r}: {value!r}; "
                    f"expected one of {param.choices}."
                )
            return value
        return value

    @classmethod
    def from_values(cls, raw_values: Dict[str, Any]) -> GeneratedConfig:
        """Construct a typed tree at a YAML/JSON or programmatic mapping boundary."""
        if not isinstance(raw_values, dict):
            raise ValueError("Config root must be a mapping.")
        params = cls.runtime_params() if raw_values.get("config_version") == 2 else cls.params
        raw_values = copy.deepcopy(raw_values)
        for param in params:
            node = raw_values
            for part in param.key.split("."):
                node = node.get(part, _MISSING) if isinstance(node, dict) else _MISSING
            if node is not _MISSING and node is not None:
                _deep_set(raw_values, param.key, cls.coerce_value(param, node))
        return _config_model(params=params, values=raw_values,
                             name=cls.algo_name.title() + "LoadedConfig")

    @classmethod
    def apply_overrides(
        cls, config: Union[GeneratedConfig, common.RuntimeArgs],
        overrides: Optional[Dict[str, Any]] = None,
    ) -> GeneratedConfig:
        """Return a new validated tree with schema-coerced overrides."""
        if isinstance(config, common.RuntimeArgs):
            raise TypeError("Use native CLI overrides for RuntimeArgs")
        raw_values = config.model_dump()
        schema = cls.schema_keys()
        for key, raw in (overrides or {}).items():
            param = schema.get(key)
            if param is None:
                raise ValueError(f"Unknown parameter {key!r} for algorithm {cls.algo_name!r}.")
            _deep_set(raw_values, param.key, copy.deepcopy(cls.coerce_value(param, raw)))
        return cls.from_values(raw_values)

    @classmethod
    def validate(cls, config: Union[GeneratedConfig, common.RuntimeArgs]) -> GeneratedConfig | common.RuntimeArgs:
        """Validate a typed config, returning the normalized tree."""
        if isinstance(config, common.RuntimeArgs):
            cls().validate_typed(config)
            return config
        raw_values = config.model_dump()
        if raw_values.get("config_version") == 2:
            return cls.validate_runtime(config)
        cls._validate_values(raw_values)
        return cls.from_values(raw_values)

    @classmethod
    def _validate_values(cls, raw_values: Dict[str, Any]) -> None:
        """Coerce and check serialized leaves before constructing a model."""
        if raw_values.get("algo_name") not in (cls.algo_name, *cls.aliases):
            raise ValueError(f"algo_name mismatch: config declares {raw_values.get('algo_name')!r} "
                             f"but the generator is {cls.algo_name!r}.")
        schema = cls.schema_keys()
        existing = _flatten(raw_values)
        known = set(schema)
        for path in existing:
            if path not in known and not any(path.startswith(prefix + ".") for prefix in known):
                raise ValueError(f"Unknown config key: {path!r}.")
        for key, param in schema.items():
            if param.required and key not in existing:
                raise ValueError(f"Missing required parameter {key!r} ({param.comment})")
            if key in existing:
                coerced = cls.coerce_value(param, existing[key])
                if coerced is not None or param.required:
                    cls._validate_native(param, coerced)
                _deep_set(raw_values, key, coerced)
        cls._validate_cross(cls.from_values(raw_values))

    @classmethod
    def _validate_cross(cls, config: Union[GeneratedConfig, common.RuntimeArgs]) -> None:
        """Require connection settings when the family block is supplied."""
        if isinstance(config, common.RuntimeArgs):
            return
        family_config = getattr(config.llm, "family_config", None)
        if not family_config:
            return
        for field, label in (("api_base", "llm.family_config.api_base"),
                             ("endpoint_env_vars", "llm.family_config.endpoint_env_vars")):
            if not getattr(family_config, field, None):
                raise ValueError(f"{label} is required when the llm.family_config block "
                                 "is present — fill it in, or delete the block to use "
                                 "llm.family (LLM_CONFIGS fallback registry).")

    # ------------------------------------------------------------------
    # YAML generation
    # ------------------------------------------------------------------

    def generate(
        self,
        overrides: Optional[Dict[str, Any]] = None,
        *,
        filepath: Optional[str] = None,
        run_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        echo: bool = True,
    ) -> str:
        """Merge overrides over the defaults, render commented YAML, write.

        Path resolution (CLI_DESIGN.md sec. 2):
            With ``-filepath`` the file is written there (relative paths
            resolve against the current working directory; parent
            directories are created; an existing file is overwritten).
            Without it the file lands at
            ``<os.getcwd()>/configs/<run_name>.yaml`` where ``run_name``
            (the CLI's ``-run_name``) defaults to
            ``<algo>_<YYYYmmdd_HHMMSS>``.

        Echoes ``Config written to: <absolute path>`` on stdout (the hard
        requirement) and returns the absolute path.
        """
        if run_name is None:
            run_name = (
                f"{self.algo_name}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )

        config: Union[GeneratedConfig, common.RuntimeArgs] = self.apply_runtime_overrides(
            self.runtime_config(run_name=run_name, dataset_name=dataset_name), overrides)
        raw_values = config.model_dump()

        if filepath:
            target = os.path.abspath(os.path.expanduser(filepath))
        else:
            target = os.path.abspath(
                os.path.join(os.getcwd(), "configs", f"{run_name}.yaml")
            )

        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        # Preserve source paths when the YAML lives in a different directory.
        origin = os.getcwd()
        config_dir = os.path.dirname(target)
        def source_path(path):
            absolute = os.path.abspath(os.path.join(origin, path))
            try:
                return os.path.relpath(absolute, config_dir)
            except ValueError:
                # Windows cannot express a relative path across drives.
                return absolute

        raw_values["dataset"]["data_dir"] = source_path(raw_values["dataset"]["data_dir"])
        raw_values["dataset"]["path"] = {
            split: source_path(path) if path is not None else None
            for split, path in raw_values["dataset"]["path"].items()
        }
        rendered = _CommentingYamlEmitter(self, raw_values).render()
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(rendered)

        if echo:
            print(f"Config written to: {target}")

        return target

    @classmethod
    def dataset_config(cls, mode="file"):
        """Compatibility adapter for the algorithm-independent dataset template."""
        return dataset_config(mode)

    @classmethod
    def prompt_config(cls):
        """Compatibility adapter for the algorithm-independent prompt template."""
        return prompt_config()

    @classmethod
    def algo_config(
        cls: Type["AlgorithmConfigGenerator"],
        *,
        dataset_path: Union[str, os.PathLike] = "my_dataset.yaml",
        initial_prompt_path: Union[str, os.PathLike] = "my_initial_prompts.yaml",
    ) -> GeneratedConfig:
        """Return a validated typed model for the algorithm configuration."""
        raw_values = {}
        for param in cls.runtime_params():
            if param.key.startswith(("algorithm.", "run.")) and not param.key.startswith("algorithm.prompt"):
                _deep_set(raw_values, param.key, copy.deepcopy(param.default))
        legacy = cls.default_config().model_dump()
        raw_values["algorithm"]["name"] = cls.algo_name
        for key, value in legacy["run"].items():
            if key == "name":
                raw_values["run"]["name"] = value
            elif key in raw_values["algorithm"]:
                raw_values["algorithm"][key] = value
            elif key in raw_values["run"]:
                raw_values["run"][key] = value
        raw_values["run"]["output_dir"] = legacy["output"]["dir"]
        train = raw_values.pop("algorithm")
        train.pop("name")
        from .runtime_config import LLMConfig

        # Generated templates deliberately leave required model names unset.
        llm_fields = {}
        for key, model_field in LLMConfig.model_fields.items():
            field_type = model_field.annotation
            default = model_field.default
            if model_field.is_required():
                field_type = Optional[field_type]
                default = None
            llm_fields[key] = (field_type, default)
        algo_llm_model = create_model(
            cls.algo_name + "LLMConfig", __base__=Typed, **llm_fields
        )

        field_types = {
            "int": int,
            "float": float,
            "bool": bool,
            "str": str,
            "list[str]": List[str],
            "list[int]": List[int],
            "list[float]": List[float],
            "list[dict]": List[Dict[str, Any]],
            "dict": Dict[str, Any],
            "path": str,
            "enum": str,
        }
        train_fields = {}
        for param in cls.runtime_params():
            if not param.key.startswith("algorithm."):
                continue
            key = param.key.removeprefix("algorithm.")
            if "." in key or key in ("name", "prompt"):
                continue
            if key.endswith("_llm"):
                field_type = algo_llm_model
            elif key == "cfg_prompt_ids":
                field_type = List[Union[StrictInt, StrictStr]]
            elif key in ("loss_batch_size", "gradient_batch_size"):
                field_type = int
            elif param.type == "any":
                raise ValueError(
                    f"Cannot build typed algo config for unsupported "
                    f"parameter type 'any': {param.key!r}."
                )
            else:
                field_type = field_types[param.type]
            if param.choices:
                field_type = Literal[tuple(param.choices)]
            default = train[key]
            if default is None:
                field_type = Optional[field_type]
            constraints = {}
            if key in (
                "steps", "batch_size", "num_candidates",
                "seed_population_size", "population_size",
            ):
                constraints["gt"] = 0
            train_fields[key] = (
                field_type,
                Field(default, description=param.comment, **constraints),
            )

        train_model = create_model(
            cls.algo_name + "TrainConfig", __base__=Typed, **train_fields
        )
        pareto_defaults = {"pareto_sample_size": None, "max_sampled_combinations": 10000,
                           "metrics": None, "reference_point": None}
        pareto_model = create_model(
            cls.algo_name + "ParetoConfig",
            __base__=Typed,
            pareto_sample_size=(Optional[int], Field(default=None, gt=0)),
            max_sampled_combinations=(int, Field(default=10000, gt=0)),
            metrics=(Optional[List[str]], Field(default=None, min_length=1)),
            reference_point=(Optional[List[float]], None),
        )
        eval_defaults = {
            "metrics": ["accuracy"],
            "size": None,
            "seed": 42,
            "prompts": None,
            "pareto": pareto_defaults,
        }
        eval_model = create_model(
            cls.algo_name + "EvalConfig",
            __base__=Typed,
            metrics=(List[str], Field(default=["accuracy"], min_length=1)),
            prompts=(Optional[List[str]], Field(default=None, min_length=1)),
            size=(Optional[float], Field(default=None, gt=0, allow_inf_nan=False)),
            seed=(int, Field(default=42, ge=0)),
            pareto=(pareto_model, pareto_defaults),
        )
        run_model = create_model(
            cls.algo_name + "RunConfig",
            __base__=GeneratedConfig,
            name=(str, "run"),
            output_dir=(str, Field(default="outputs/run", min_length=1)),
            start_step=(int, Field(default=1, gt=0)),
            substep_delay=(float, Field(default=1.5, ge=0)),
            verbosity=(int, Field(default=1, ge=0)),
            overwrite=(bool, False),
        )
        config_model = create_model(
            cls.algo_name + "Config",
            __base__=GeneratedConfig,
            name=(Literal[tuple((cls.algo_name, *cls.aliases))], cls.algo_name),
            train=(train_model, ...),
            infer=(InferenceArgs, Field(default_factory=InferenceArgs)),
            eval=(eval_model, eval_defaults),
            dataset=(str, os.fspath(dataset_path)),
            prompt=(str, os.fspath(initial_prompt_path)),
            run=(run_model, raw_values["run"]),
        )
        return config_model(
            name=cls.algo_name,
            train=train,
            eval=eval_defaults,
            dataset=os.fspath(dataset_path),
            prompt=os.fspath(initial_prompt_path),
            run=raw_values["run"],
        )

    def generate_section(self, section, *, filepath, mode="file", overwrite=False,
                         dataset_path="my_dataset.yaml", initial_prompt_path="my_initial_prompts.yaml", echo=True):
        """Write a decoupled template atomically refusing existing files by default."""
        if section not in ("dataset", "prompt", "algo"):
            raise ValueError(f"Unknown generation section: {section}")
        if section == "dataset":
            return generate_dataset_config(filepath=filepath, mode=mode, overwrite=overwrite, echo=echo)
        if section == "prompt":
            return generate_prompt_config(filepath, overwrite=overwrite, echo=echo)
        config: Union[GeneratedConfig, common.RuntimeArgs] = self.algo_config(dataset_path=dataset_path, initial_prompt_path=initial_prompt_path)
        raw_values = config.model_dump(mode="json")
        schema = {p.key: p for p in self.runtime_params()}
        comments = {
            "dataset.setup": "Mode-specific data preparation settings; generation does not download or read data.",
            "dataset.input_cols": "Input columns supplied to the predictor; edit to match your data.",
            "dataset": "Dataset YAML path, resolved relative to this main YAML.",
            "prompt": "Prompt YAML or saved prompt JSON path, resolved relative to this main YAML.",
            "train": "Algorithm-specific training settings; override leaves with --train.<field>.",
            "eval": "Saved-prompt evaluation settings; training does not run evaluation.",
            "infer": "Independent inference settings; never computes metrics or loads optimizer models.",
            "infer.task_llm": "Null inherits train.task_llm; a partial mapping overrides only supplied fields.",
            "infer.infer_size": "Null selects all rows; positive fractions <= 1 or integral counts > 1.",
            "infer.seed": "Deterministic inference sampling seed.",
            "eval.metrics": "Metrics computed on the shared test sample; defaults to accuracy only.",
            "eval.size": ("Positive fraction <= 1 or integral row count of the full test file; overrides the "
                          "run's saved test_size. Null evaluates the run's saved test split."),
            "eval.seed": "Deterministic seed used to sample test rows for all selected prompts.",
            "eval.prompts": ("Saved prompt IDs, best_macro (OPRO/GPO/TextGrad) or final_front (EmoPrompt); "
                                     "explicit IDs disable eval.pareto. Null = Pareto sampling if pareto_sample_size "
                                     "is set, else the run's own final selection."),
            "eval.pareto": "Sampled prompt-group hypervolume during eval; null pareto_sample_size disables it.",
            "eval.pareto.pareto_sample_size": "Prompts per sampled group (a subset sampled for hypervolume), not the Pareto-front size; set to evaluate every saved prompt.",
            "eval.pareto.max_sampled_combinations": "Maximum number of distinct sampled groups of pareto_sample_size prompts.",
            "eval.pareto.metrics": ("Registered metrics (accuracy, mae, ...) forming one hypervolume objective per task; "
                                    "null falls back to eval.metrics."),
            "eval.pareto.reference_point": "Maximize-oriented reference, one value per task x metric (minimize negated); null = zeros.",
            "algorithm.task_losses": "Task losses section in the SAME dataset YAML; keep these references identical.",
            "algorithm.initial_prompt": "Initial prompt YAML file; relative to this algorithm YAML.",
            "dataset.setup.require_login": "HF only: log in with the configured token; saves HF credentials, not Git credentials.",
            "dataset.tasks.target.output_spec": ("Declarative TaskOutputSpec mapping; no inline Python or callable code. "
                                         "Optional criteria describe each level/label for decision models."),
        }
        params = []
        def describe(mapping, prefix=""):
            for key, value in mapping.items():
                dotted = f"{prefix}.{key}" if prefix else key
                lookup = "algorithm." + dotted if dotted.startswith("prompt.") else dotted
                if dotted.startswith("train."):
                    lookup = "algorithm." + dotted.removeprefix("train.")
                elif dotted == "name":
                    lookup = "algorithm.name"
                lookup = lookup.replace("dataset.setup.", "dataset.")
                original = schema.get(lookup)
                comment = comments.get(dotted) or (original.comment if original else f"Editable {key.replace('_', ' ')}.")
                params.append(ConfigParam(dotted, "any", value, comment))
                if isinstance(value, dict) and value:
                    describe(value, dotted)
        describe(raw_values)
        target = os.path.abspath(os.path.expanduser(os.fspath(filepath)))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        rendered = _CommentingYamlEmitter(self, raw_values, params=params).render()
        with open(target, "w" if overwrite else "x", encoding="utf-8") as stream:
            stream.write(rendered)
        if echo:
            print(f"Config written to: {target}")
        return target

    @classmethod
    def runtime_params(cls):
        """Version-2 schema derived from the existing commented descriptors."""
        from dataclasses import replace

        from .runtime_config import LLMConfig, ReasoningLevel
        result = []
        for param in cls.params:
            key = param.key
            if key.startswith("llm.") or key in ("prompt.initial_prompts", "prompt.initial_prompt", "prompt.seed_population_size", "algorithm.dataset_name", "algorithm.seed_population", "dataset.tasks"):
                continue
            if key == "algo_name":
                key = "algorithm.name"
            elif key.startswith("run.") and key not in ("run.name", "run.start_step", "run.verbosity", "run.substep_delay"):
                key = "algorithm." + key[4:]
            elif key.startswith("output."):
                key = "run." + ("output_dir" if key == "output.dir" else key[7:])
            comment = param.comment
            if key == "dataset.name":
                comment = "Editable dataset identifier; no dataset preset lookup."
            result.append(replace(param, key=key, comment=comment))
        result.append(ConfigParam("algorithm.prompt", "dict", {}, "Prompt rendering metadata; independent of the dataset."))
        for key, typ, default, comment in [
            ("dataset.mode", "enum", "file", "Data source: local files or Hugging Face (loaded only at runtime)."),
            ("dataset.path", "dict", {}, "Split-to-path mapping; train/test required in file mode. Relative paths resolve from the config file."),
            ("dataset.format", "enum", "parquet", "Local file format: parquet or csv."),
            ("dataset.hf_id", "str", None, "Hugging Face dataset ID; required in huggingface mode."),
            ("dataset.hf_config", "str", None, "Optional Hugging Face configuration name."),
            ("dataset.hf_split_configs", "dict", {}, "Per-split HF configuration overrides, e.g. test: wildguardtest."),
            ("dataset.require_login", "bool", False, "Log in with the configured token before HF downloads; saves HF credentials."),
            ("dataset.hf_api_key", "str", None, "Optional environment-variable name for a Hugging Face token; never a token value."),
            ("dataset.split_map", "dict", {"train": "train", "test": "test"}, "Logical split to HF split expression; missing val uses a deterministic held-out training subset."),
            ("dataset.input_cols", "list[str]", ["input"], "Input column names; set explicitly for your dataset."),
            ("dataset.tasks", "dict", {}, "Explicit task metadata keyed by task name, with ground truth, output specification, mappings and loss."),
            ("dataset.val_size", "int", None, "Validation size; null uses val_fraction of the source training split."),
            ("dataset.val_fraction", "float", 0.2, "Fraction held out from training when no explicit validation source exists."),
            ("algorithm.prompt.prefix", "str", "", "Prompt prefix, rendered once and preserved in artifacts."),
            ("algorithm.prompt.skeleton", "str", "", "Frozen prompt skeleton; independent of data-source metadata."),
            ("algorithm.prompt.task_output_mappings", "dict", {}, "Prompt output label mappings."),
            ("algorithm.prompt.evaluation_directive", "str", "Return the requested task outputs as JSON.", "Prompt evaluation directive."),
            ("algorithm.prompt.task_output_formats", "dict", {}, "Per-task output format overrides; stored with the prompt, not the data source."),
            ("algorithm.prompt.input_col_labels", "dict", {}, "Input column display labels; stored in exported prompts."),
            ("algorithm.prompt.initial_instruction", "dict", None, "Instruction library: seed integer keys or saved six-character hash IDs mapped to {task_name: {instructions, criteria}}."),
            ("algorithm.prompt.initial_instructions", "list[dict]", None, "Legacy internal instruction maps; do not combine with initial_instruction."),
            ("algorithm.cfg_prompt_ids", "any", None, "Instruction IDs selected from the prompt library; null selects the first ID(s) in file order."),
        ]:
            choices = {"dataset.mode": ["file", "huggingface"], "dataset.format": ["parquet", "csv"]}.get(key)
            result.append(ConfigParam(key, typ, default, comment, choices=choices))
        for role in cls.llm_roles:
            prefix = f"algorithm.{role}_llm"
            result.append(ConfigParam(prefix, "dict", {}, f"LLM invocation settings for the {role} role."))
            for field, info in LLMConfig.model_fields.items():
                default = None if info.is_required() else info.default
                typ = "any"
                choices = None
                if field in ("name", "api_base"):
                    typ = "str"
                elif field == "api_key_name":
                    # One env-var name or a list of names; LLMConfig validates both forms.
                    typ = "any"
                elif field == "reasoning":
                    typ, choices, default = "enum", [v.value for v in ReasoningLevel], "none"
                elif field in ("max_tokens", "max_concurrent", "num_retries", "max_calls_5h", "max_calls_1w"):
                    typ = "int"
                else:
                    typ = "float"
                if field == "temperature":
                    default = cls.temperature_defaults[role]
                comments = {"name": "REQUIRED: LiteLLM model name. For a direct provider use <provider>/<vendor>/<model>, e.g. openrouter/deepseek/deepseek-v4.1-flash with api_base null. For a gateway or self-hosted endpoint use openai/<gateway-id>, e.g. openai/deepseek-v4.1-flash-max, and set api_base to that endpoint.",
                            "api_key_name": "REQUIRED: environment-variable name holding the API key, or a list of names to round-robin across keys; never store secrets here.",
                            "api_base": "Optional API base; null uses LiteLLM provider routing. Set it only for a gateway or self-hosted OpenAI-compatible endpoint.",
                            "reasoning": "Reasoning effort: none, low, medium, high, xhigh or max."}
                result.append(ConfigParam(f"{prefix}.{field}", typ, default,
                                         comments.get(field, f"Per-role {field.replace('_', ' ')}; null disables optional limits/pricing."),
                                         choices=choices, required=field in ("name", "api_key_name")))
        return list({p.key: p for p in result}.values())

    @classmethod
    def runtime_config(cls, *, run_name: Optional[str] = None, dataset_name: Optional[str] = None) -> GeneratedConfig:
        """Return the validated version-2 configuration template as a Typed model."""
        legacy = cls.default_config(run_name=run_name, dataset_name=dataset_name).model_dump()
        raw_values = {}
        for param in cls.runtime_params():
            _deep_set(raw_values, param.key, copy.deepcopy(param.default))
        raw_values["config_version"] = 2
        raw_values["algorithm"]["name"] = cls.algo_name
        raw_values["run"].update({k: v for k, v in legacy["run"].items() if k in raw_values["run"]})
        raw_values["run"]["output_dir"] = legacy["output"]["dir"]
        for key, value in legacy["run"].items():
            if key != "name" and key in raw_values["algorithm"]:
                raw_values["algorithm"][key] = value
        for key, value in legacy["algorithm"].items():
            if key in raw_values["algorithm"]:
                raw_values["algorithm"][key] = value
        name = dataset_name or cls.dataset_info.name
        generic = cls.dataset_config("file")
        setup = generic["dataset"].pop("setup")
        raw_values["dataset"].update(generic["dataset"], **setup)
        raw_values["dataset"]["name"] = name
        raw_values["algorithm"]["prompt"] = cls.prompt_config()["prompt"]
        library = raw_values["algorithm"]["prompt"].pop("initial_instruction")
        raw_values["algorithm"]["prompt"]["initial_instructions"] = list(library.values())
        raw_values["task_losses"] = generic["task_losses"]
        return _config_model(params=cls.runtime_params(), values=raw_values,
                             name=cls.algo_name.title() + "RuntimeConfig")

    @classmethod
    def apply_runtime_overrides(
        cls, config: Union[GeneratedConfig, common.RuntimeArgs], overrides=None,
    ) -> GeneratedConfig:
        if isinstance(config, common.RuntimeArgs):
            raise TypeError("Use native CLI overrides for RuntimeArgs")
        raw_values = config.model_dump()
        schema = {p.key: p for p in cls.runtime_params()}
        for key, value in (overrides or {}).items():
            if key.startswith("run.") and key not in schema:
                key = "algorithm." + key[4:]
            if key not in schema:
                raise ValueError(f"Unknown parameter {key!r}")
            _deep_set(raw_values, key, cls.coerce_value(schema[key], value))
        return cls.from_values(raw_values)

    @classmethod
    def validate_runtime(cls, config: Union[GeneratedConfig, common.RuntimeArgs]) -> GeneratedConfig | common.RuntimeArgs:
        if isinstance(config, common.RuntimeArgs):
            cls().validate_typed(config)
            return config
        raw_values = config.model_dump()
        from .runtime_config import DatasetConfig, LLMConfig
        schema = {p.key: p for p in cls.runtime_params()}
        existing = _flatten(raw_values)
        defaults = cls.runtime_config(dataset_name=raw_values.get("dataset", {}).get("name")).model_dump()
        for key, param in schema.items():
            if key in ("algorithm.prompt.initial_instruction", "algorithm.prompt.initial_instructions"):
                continue
            current, node = raw_values, defaults
            for part in key.split("."):
                current = current.get(part, _MISSING) if isinstance(current, dict) else _MISSING
                node = node.get(part, _MISSING) if isinstance(node, dict) else _MISSING
            if current is _MISSING and node is not _MISSING and not param.required:
                _deep_set(raw_values, key, copy.deepcopy(node))
        for key, value in existing.items():
            if key == "algorithm.initial_prompt":
                continue  # legacy key: tolerated for older hand-written configs, no longer emitted
            if key not in schema and not any(key.startswith(p + ".") and schema[p].type in ("dict", "any") for p in schema):
                raise ValueError(f"Unknown config key: {key!r}")
            if key in schema:
                _deep_set(raw_values, key, cls.coerce_value(schema[key], value))
        for key, param in schema.items():
            if param.required and key not in existing:
                raise ValueError(f"Missing required parameter {key!r}")
        algorithm = raw_values.get("algorithm", {})
        if algorithm.get("name") not in (cls.algo_name, *cls.aliases):
            raise ValueError("algorithm.name does not match generator")
        dataset_cfg = DatasetConfig(**raw_values.get("dataset", {}))
        instructions = _select_instruction_maps(
            algorithm, [e["task_name"] for e in dataset_cfg.task_entries()], cls.algo_name
        )
        if instructions is not None:
            _validate_instruction_maps(
                instructions,
                [e["task_name"] for e in dataset_cfg.task_entries()],
                "algorithm.prompt.initial_instructions",
                allow_multiple=cls.algo_name == "emoprompt",
            )
        for role in cls.llm_roles:
            LLMConfig(**algorithm.get(f"{role}_llm", {}))
        for key in ("steps", "batch_size", "num_candidates"):
            if algorithm.get(key, 1) <= 0:
                raise ValueError(f"algorithm.{key} must be positive")

        return cls.from_values(raw_values)

    @classmethod
    def load_config(cls, path):
        """Load section/file data with native YAML/JSON decoding, not CLI parsing."""
        import yaml
        with open(path, encoding="utf-8") as stream:
            raw_values = yaml.safe_load(stream)
        return cls.validate(cls.from_values(raw_values))

    def validate_typed(self, runtime: common.RuntimeArgs) -> None:
        """Validate typed inputs without assembling a legacy configuration tree."""
        command = runtime.config
        if command.name not in (self.algo_name, *self.aliases):
            raise ValueError("name does not match generator")
        if self.algo_name == "emoprompt" and command.train.seed_population_size is None:
            object.__setattr__(command.train, "seed_population_size", command.train.population_size)
        for param in self.runtime_params():
            if not param.key.startswith("algorithm."):
                continue
            key = param.key.removeprefix("algorithm.")
            if "." in key or key in ("name", "prompt"):
                continue
            value = getattr(command.train, key, None)
            if param.required and value is None:
                raise ValueError(f"Missing required parameter train.{key}")
            if value is not None and not key.endswith("_llm"):
                self._validate_native(param, value)
        self._typed_instructions(runtime)

    def _typed_instructions(self, runtime: common.RuntimeArgs):
        if runtime.prompt is None:
            return None
        prompt = runtime.prompt.prompt
        names = [entry["task_name"] for entry in runtime.dataset.dataset.task_entries()]
        library = prompt.initial_instruction
        validate_instruction_library(library, label="prompt.initial_instruction", task_names=names)
        count = runtime.config.train.seed_population_size if self.algo_name == "emoprompt" else 1
        selected = getattr(runtime.config.train, "cfg_prompt_ids", None)
        selected = list(library)[:count] if selected is None else selected
        # CLI list tokens are strings; numeric seed-library keys are not run IDs.
        selected = [int(key) if isinstance(key, str) and key.isdecimal()
                    and key not in library and int(key) in library else key
                    for key in selected]
        if len(selected) != count or len(set(selected)) != len(selected):
            raise ValueError(f"train.cfg_prompt_ids requires exactly {count} distinct IDs; seeds are not repeated")
        if any(key not in library for key in selected):
            raise ValueError("train.cfg_prompt_ids contains unknown or invalid IDs")
        object.__setattr__(runtime.config.train, "cfg_prompt_ids", list(selected))
        return [library[key] for key in selected]

    def instantiate_typed(self, runtime: common.RuntimeArgs, *, llms=None):
        from .algo_builder import AlgorithmBuilder
        from .prompt_template import PromptTemplate
        self.validate_typed(runtime)
        dataset = runtime.dataset.dataset.build()
        builder = AlgorithmBuilder(dataset=dataset)
        maps = self._typed_instructions(runtime)
        if runtime.prompt_artifact:
            prompt = PromptTemplate.load_artifact(runtime.prompt_artifact)
            seeds = [prompt] * runtime.config.train.seed_population_size if self.algo_name == "emoprompt" else None
        else:
            settings = runtime.prompt.prompt
            prompt = builder.get_initial_prompt(tasks=dataset.tasks)
            rendering = {key: getattr(settings, key) for key in (
                "prefix", "skeleton", "task_output_mappings", "evaluation_directive",
                "task_output_formats", "input_col_labels")}
            prompt = PromptTemplate(**{**prompt.model_dump(), **rendering})
            if maps:
                maps = maps if isinstance(maps, list) else [maps]
                seeds = [prompt.with_instructions(instructions) for instructions in maps]
                prompt = seeds[0]
            else:
                seeds = None
            if self.algo_name == "emoprompt" and not seeds:
                seeds = [prompt] * runtime.config.train.seed_population_size
        prompt = prompt.with_resolved_criteria(task_output_specs=dataset.task_output_specs)
        seeds = [seed.with_resolved_criteria(task_output_specs=dataset.task_output_specs)
                 for seed in seeds] if seeds is not None else None
        for candidate in seeds or [prompt]:
            if {t.task_name for t in candidate.tasks} != {t.task_name for t in dataset.tasks} or set(candidate.input_col_labels) != set(dataset.input_cols):
                raise ValueError("Prompt artifact task/input contract differs from dataset")
        pools = {} if llms is None else llms
        try:
            if llms is None:
                for role in self.llm_roles:
                    pools[role + "_model"] = getattr(runtime.config.train, role + "_llm").build()
            context = RunConfigContext(builder=builder, llms=pools, tasks=dataset.tasks,
                                       dataset=dataset, initial_prompt=prompt, initial_prompts=seeds)
            return self.build_algorithm(runtime, context), context
        except Exception:
            if llms is None:
                for pool in pools.values():
                    pool.stop()
            raise

    def instantiate_file(self, path, *, llms=None):
        return self.instantiate(self.load_config(path), llms=llms, base_dir=os.path.dirname(os.path.abspath(path)))

    def instantiate(self, config: Union[GeneratedConfig, common.RuntimeArgs], *, llms=None, base_dir=None):
        """Materialize an algorithm and context, without registry setup or API calls when pools are supplied."""
        if isinstance(config, common.RuntimeArgs):
            return self.instantiate_typed(config, llms=llms)
        from .algo_builder import AlgorithmBuilder
        from .prompt_template import PromptTemplate
        from .runtime_config import DatasetConfig, LLMConfig
        if config.config_version != 2:
            raise ValueError("instantiate requires a version-2 runtime config")
        config = self.validate_runtime(config)
        algorithm = config.algorithm
        ds_config = DatasetConfig(**config.dataset.model_dump())
        root = base_dir or os.getcwd()
        source = ds_config.model_dump()
        source["data_dir"] = os.path.join(root, source["data_dir"])
        source["path"] = {s: os.path.join(root, p) if p is not None else None for s, p in source["path"].items()}
        dataset = DatasetConfig(**source).build()
        tasks = dataset.tasks
        builder = AlgorithmBuilder(dataset=dataset)
        prompt_settings = algorithm.prompt.model_dump()
        task_names = [t.task_name for t in tasks]
        instruction_maps = _select_instruction_maps(algorithm.model_dump(), task_names, self.algo_name)
        if instruction_maps is not None:
            _validate_instruction_maps(
                instruction_maps, task_names, "algorithm.prompt.initial_instructions",
                allow_multiple=self.algo_name == "emoprompt",
            )
        prompt_overrides = {k: v for k, v in prompt_settings.items()
                            if k not in ("initial_instruction", "initial_instructions") and v is not None}
        def resolve(value):
            if isinstance(value, str):
                return PromptTemplate.load_artifact(os.path.join(root, value))
            if isinstance(value, dict) and "skeleton" in value:
                return PromptTemplate.from_artifact(value)
            prompt = builder.get_initial_prompt(tasks=tasks)
            prompt = PromptTemplate(**{**prompt.model_dump(), **prompt_overrides})
            if value is not None:
                _validate_instruction_maps([value], task_names, "algorithm.initial_prompt")
                prompt = prompt.with_instructions(value)
            return prompt
        initial = getattr(algorithm, "initial_prompt", None)
        if isinstance(initial, list):
            seeds = [resolve(v) for v in initial]
        elif self.algo_name == "emoprompt" and isinstance(instruction_maps, list):
            if len(instruction_maps) == 1 and "initial_instruction" not in prompt_settings:
                # Legacy direct callers may seed the whole population with one map.
                instruction_maps = instruction_maps * _seed_count(algorithm)
            seeds = [resolve(v) for v in instruction_maps]
        else:
            seeds = None
        if seeds and self.algo_name != "emoprompt":
            raise ValueError("Only population algorithms accept a list of initial prompts")
        if self.algo_name == "emoprompt" and not seeds:
            seeds = [resolve(initial) for _ in range(_seed_count(algorithm))]
        prompt = seeds[0] if seeds else resolve(initial)
        single_map = instruction_maps
        if isinstance(instruction_maps, list) and len(instruction_maps) == 1:
            single_map = instruction_maps[0]
        if isinstance(single_map, dict) and initial is None:
            instruction = dict(single_map)
            prompt = prompt.with_instructions(instruction)
            seeds = [s.with_instructions(instruction) for s in seeds] if seeds else seeds
        prompt = prompt.with_resolved_criteria(task_output_specs=dataset.task_output_specs)
        seeds = [seed.with_resolved_criteria(task_output_specs=dataset.task_output_specs)
                 for seed in seeds] if seeds is not None else None
        for candidate in seeds or [prompt]:
            if {t.task_name for t in candidate.tasks} != {t.task_name for t in tasks} or set(candidate.input_col_labels) != set(dataset.input_cols):
                raise ValueError("Prompt artifact task/input contract differs from dataset")
        role_configs = {f"{role}_model": LLMConfig(**getattr(algorithm, f"{role}_llm").model_dump()) for role in self.llm_roles}
        owned = llms is None
        pools = {} if owned else llms
        try:
            if owned:
                for role, role_config in role_configs.items():
                    pools[role] = role_config.build()
            ctx = RunConfigContext(builder=builder, llms=pools, tasks=tasks, dataset=dataset,
                                   initial_prompt=prompt, initial_prompts=seeds)
            legacy = self.default_config(run_name=config.run.name, dataset_name=ds_config.name).model_dump()
            legacy["run"].update({k: v for k, v in algorithm.model_dump().items() if k != "name" and k in legacy["run"]})
            legacy["run"].update({k: v for k, v in config.run.model_dump().items() if k in legacy["run"]})
            legacy["algorithm"].update({k: v for k, v in algorithm.model_dump().items() if k in legacy["algorithm"]})
            if self.algo_name == "emoprompt":
                legacy["algorithm"]["dataset_name"] = ds_config.name
            legacy["task_losses"] = config.task_losses
            for role in self.llm_roles:
                legacy["llm"]["temperatures"][role] = role_configs[f"{role}_model"].temperature
            return self.build_algorithm(self.from_values(legacy), ctx), ctx
        except Exception:
            if owned:
                for pool in pools.values():
                    pool.stop()
            raise

    # ------------------------------------------------------------------
    # Run-side construction (CLI_DESIGN.md sec. 3.3 responsibility 5)
    # ------------------------------------------------------------------

    @staticmethod
    def training_settings(config: Union[GeneratedConfig, common.RuntimeArgs]) -> Typed:
        if isinstance(config, common.RuntimeArgs):
            return config.config.train
        return config.algorithm

    @staticmethod
    def training_value(settings: Typed, name: str):
        return getattr(settings, name)

    def _training_kwargs(
        self, config: Union[GeneratedConfig, common.RuntimeArgs], ctx: RunConfigContext
    ) -> TrainingKwargs:
        """Return validated fields shared by every algorithm constructor."""
        train = config.config.train if isinstance(config, common.RuntimeArgs) else config.run
        run = config.config.run if isinstance(config, common.RuntimeArgs) else config.run
        fields = ("steps", "batch_size", "loss_batch_size", "gradient_batch_size",
                  "num_task_demonstrations", "num_candidates", "val_size")
        return TrainingKwargs(**{"tasks": ctx.tasks,
            **{key: getattr(train, key) for key in fields},
            "name": run.name, "verbosity": run.verbosity, "substep_delay": run.substep_delay})

    def _temperature_kwargs(
        self, config: Union[GeneratedConfig, common.RuntimeArgs], roles: Sequence[str]
    ) -> TemperatureKwargs:
        """Validated per-role ``*_llm_temperature`` constructor fields from
        ``llm.temperatures``."""
        fields: Dict[str, str] = {
            "task": "task_llm_temperature",
            "optimizer": "optimizer_llm_temperature",
            "gradient": "gradient_llm_temperature",
            "loss": "loss_llm_temperature",
        }
        unknown: Set[str] = set(roles) - fields.keys()
        if len(unknown) > 0:
            raise ValueError(f"Unknown temperature roles {sorted(unknown)}; expected {list(fields)}.")
        # Morphic materializes defaults, so exclude_unset alone does not omit unused roles.
        omitted: Dict[str, Any] = {
            field: (Optional[float], Field(None, exclude=True, ge=0, le=2))
            for role, field in fields.items() if role not in roles
        }
        model: Type[TemperatureKwargs] = create_model(
            "SelectedTemperatureKwargs", __base__=TemperatureKwargs, **omitted
        )
        if isinstance(config, common.RuntimeArgs):
            return model(**{fields[role]: getattr(config.config.train, role + "_llm").temperature
                            for role in roles})
        return model(**{fields[role]: getattr(config.llm.temperatures, role) for role in roles})

    def _resolve_task_losses(
        self, config: Union[GeneratedConfig, common.RuntimeArgs], ctx: RunConfigContext
    ) -> TaskLosses:
        """Resolve selected task losses, failing loudly when defaults are missing."""
        if isinstance(config, common.RuntimeArgs):
            losses: Dict[str, str] = config.dataset.task_losses
        else:
            losses = config.task_losses
        selected: Set[str] = {task.task_name for task in ctx.tasks}
        resolved: Dict[str, str] = {name: metric for name, metric in losses.items() if name in selected}
        if len(resolved) < len(selected):
            defaults: Dict[str, str] = ctx.builder.get_task_losses(tasks=ctx.tasks)
            for name in selected - resolved.keys():
                if name not in defaults:
                    raise ValueError(
                        f"No loss configured for selected task {name!r}; "
                        f"configured tasks: {list(losses)}, dataset defaults: {list(defaults)}."
                    )
                resolved[name] = defaults[name]
        return TaskLosses(losses=resolved)

    @abstractmethod
    def build_algorithm(
        self, config: Union[GeneratedConfig, common.RuntimeArgs], ctx: RunConfigContext
    ) -> Any:
        """Construct the algorithm instance from a validated config tree.

        Subclasses own the quirks (CLI_DESIGN.md sec. 3.3): TextGrad forces
        ``loss_batch_size = gradient_batch_size = 1`` and requires
        ``validation_metric``; OPRO/GPO/EmoPrompt pass only the task and
        optimizer LLMs.
        """


# Fuzzy key matching is intentionally disabled to avoid misleading suggestions.
# def _closest_key(key: str, candidates: Sequence[str]) -> Optional[str]:
#     """Best schema-key suggestion for an unknown override (difflib)."""
#     import difflib
#
#     matches = difflib.get_close_matches(key, candidates, n=1, cutoff=0.5)
#     return matches[0] if matches else None

# ---------------------------------------------------------------------------
# Fixed selector: CLI name -> generator class
# ---------------------------------------------------------------------------

from types import MappingProxyType

# Module paths keep selection fixed without importing algorithm modules during
# config-generator initialization (those modules import this base class).
_GENERATOR_PATHS = MappingProxyType({
    "opro": ("opro", "OproConfigGenerator"),
    "textgrad": ("textgrad", "TextGradConfigGenerator"),
    "text-g": ("textgrad", "TextGradConfigGenerator"),
    "tg": ("textgrad", "TextGradConfigGenerator"),
    "gpo": ("gpo", "GpoConfigGenerator"),
    "emoprompt": ("emoprompt", "EmoPromptConfigGenerator"),
    "emo_prompt": ("emoprompt", "EmoPromptConfigGenerator"),
})


def get_config_generator(name: str) -> type[AlgorithmConfigGenerator]:
    """Resolve one of the fixed supported selectors lazily."""
    from importlib import import_module

    try:
        module, class_name = _GENERATOR_PATHS[name]
    except KeyError:
        known = ", ".join(sorted(_GENERATOR_PATHS))
        raise KeyError(f"Unknown algorithm {name!r}. Known: {known}.") from None
    return getattr(import_module(f".algorithm.{module}", __package__), class_name)


from collections.abc import Mapping


class _FixedGenerators(Mapping[str, type[AlgorithmConfigGenerator]]):
    """Read-only class mapping; imports happen only when a value is requested."""
    def __getitem__(self, name):
        return get_config_generator(name)

    def __iter__(self):
        return iter(_GENERATOR_PATHS)

    def __len__(self):
        return len(_GENERATOR_PATHS)


ALGORITHM_GENERATORS = _FixedGenerators()


# ---------------------------------------------------------------------------
# Commenting YAML emitter
# ---------------------------------------------------------------------------

_BANNER = "=" * 69

_SECTION_HEADERS: Dict[str, str] = {
    "meta": "meta",
    "run": "run: loop and evaluation control",
    "prompt": "prompt: starting prompt(s)",
    "dataset": "dataset: data source and split sizes",
    "llm": "llm: family, per-role models, limits",
    "task_losses": "task_losses: per-task numeric metric",
    "output": "output: artifacts",
    "algorithm": "algorithm",
}

_SECTION_DESCRIPTIONS: Dict[str, str] = {
    "run": "Loop and evaluation control block.",
    "prompt": "Starting prompt(s) block.",
    "dataset": "Runtime data source and split sizes.",
    "llm": "LLM family, per-role models, and limits.",
    "output": "Output artifacts block.",
}

_MISSING = object()

# Strings that YAML would otherwise parse as non-string scalars.
_YAML_RESERVED_WORDS = {
    "true", "false", "null", "yes", "no", "on", "off", "none", "~",
}
_LOOKS_LIKE_NUMBER_RE = re.compile(
    r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$"
)
_UNSAFE_CHARS_RE = re.compile(r"[{}\[\],&#*?|>@%`'\"\\]")
_COLON_SPACE_RE = re.compile(r":[ \t]")


def _yaml_double_quoted(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _quote_string(value: str) -> str:
    """Return a YAML-safe single-line scalar for ``value``.

    Unquoted where safe (matching the style of ``CLI_DESIGN.md`` sec. 5.1),
    double-quoted otherwise.
    """
    if value == "":
        return '""'
    stripped = value.strip()
    if (
        stripped != value  # leading/trailing whitespace
        or "\n" in value
        or "\t" in value
        or value.lower() in _YAML_RESERVED_WORDS
        or _LOOKS_LIKE_NUMBER_RE.match(value)
        or _UNSAFE_CHARS_RE.search(value)
        or _COLON_SPACE_RE.search(value)
        or value[0] in "-?:"
    ):
        return _yaml_double_quoted(value)
    return value


#: Inline comments for the canonical ``dataset.tasks`` entry fields.
_TASK_FIELD_COMMENTS: Dict[str, str] = {
    "task_name": "Display name of the task.",
    "task_description": "Short description used to prompt the model.",
    "gt_col": "Ground-truth column; may equal task_name.",
}


def _yaml_key(value: str) -> str:
    """YAML mapping key: bare when plain-safe, double-quoted otherwise."""
    if value and all(char.isalnum() or char in "_-" for char in value):
        return value
    return _quote_string(value)


class _CommentingYamlEmitter:
    """Single-use renderer: schema params (declaration order) + config tree
    -> commented YAML text.

    Every documentable key gets its own ``#`` comment block directly above,
    guaranteeing the spec's core requirement: *every variable in the emitted
    YAML carries an explanatory comment*.  Non-empty mapping leaves are
    emitted as JSON (which is valid YAML flow style).
    """

    def __init__(
        self, generator: AlgorithmConfigGenerator, raw_values: Dict[str, Any],
        params: Optional[List[ConfigParam]] = None,
    ):
        self.generator = generator
        self.raw_values = raw_values
        self.params = params if params is not None else (generator.runtime_params() if raw_values.get("config_version") == 2 else generator.params)
        self._decl_idx = {
            param.key: idx for idx, param in enumerate(self.params)
        }

    # ------------------------------------------------------------------

    def render(self) -> str:
        gen = self.generator
        title = (f"PromptMOO single-run configuration — {gen.algo_name}"
                 if gen is not None else f"PromptMOO {'prompt' if 'prompt' in self.raw_values else 'dataset'} configuration")
        lines: List[str] = [
            f"# {_BANNER}",
            f"# {title}",
            "# Generated by: moose",
                        "# Editable YAML template; generation does not execute a run.",
            "# Every parameter below carries a comment describing its purpose.",
                        "# Complete task metadata, instructions and model names before use.",
            f"# {_BANNER}",
            "",
        ]

        # Group the schema by (section, parent dotted path).  Sections render
        # in first-declaration order and keys within a parent in
        # first-declaration order.
        sections: List[str] = []
        groups: Dict[Tuple[str, str], Dict[str, ConfigParam]] = {}
        for param in self.params:
            path = param.key.split(".")
            section = path[0] if path[0] in _SECTION_HEADERS else "meta"
            parent_path = ".".join(path[:-1])
            group = groups.setdefault((section, parent_path), {})
            group.setdefault(path[-1], param)
            if section not in sections:
                sections.append(section)

        for section in sections:
            if section == "meta":
                anchors = list(groups.get(("meta", ""), {}).items())
            else:
                anchors = [(section, self._section_anchor(section))]
            if not anchors:
                continue

            if section == "algorithm":
                title = f"algorithm: {gen.algorithm_title}-specific"
            else:
                title = _SECTION_HEADERS[section]
            lines.append("")
            lines.append(f"# ---- {title} ----")
            lines.append("")

            for key, param in sorted(
                anchors, key=lambda kv: self._order(kv[0], "")
            ):
                self._emit(lines, section, self.raw_values, key, param, groups)

        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------

    def _section_anchor(self, section: str) -> ConfigParam:
        """The (possibly synthetic) param describing a section's root key."""
        for param in (self.generator.params if self.generator is not None else []):
            if param.key == section:
                return param
        return ConfigParam(
            key=section,
            type="any",
            default={},
            comment=_SECTION_DESCRIPTIONS.get(
                section, f"{section} configuration block."
            ),
        )

    def _order(self, key: str, parent_path: str) -> int:
        """First-declaration index of ``parent_path.key`` (``key`` alone
        when ``parent_path`` is empty)."""
        path = f"{parent_path}.{key}" if parent_path else key
        return self._decl_idx.get(path, 10**9)

    # ------------------------------------------------------------------

    def _emit(
        self,
        lines: List[str],
        section: str,
        parent: Dict[str, Any],
        key: str,
        param: ConfigParam,
        groups: Dict[Tuple[str, str], Dict[str, ConfigParam]],
        indent: int = 0,
    ) -> None:
        pad = "  " * indent
        children = groups.get((section, param.key))
        value = parent.get(key, _MISSING)
        if key in ("initial_instruction", "initial_instructions") and value is _MISSING:
            self._comment_block(lines, param.comment, indent)
            return

        self._comment_block(lines, param.comment, indent)

        if param.key.endswith(".initial_instruction") and isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            for instruction_id, instruction_map in value.items():
                self._comment_block(lines, f"Instruction ID {instruction_id}: one entry per task.", indent + 1)
                # Hash IDs stay quoted so all-digit IDs are not re-read as integers.
                rendered_id = _yaml_double_quoted(instruction_id) if isinstance(instruction_id, str) else instruction_id
                lines.append(f"{pad}  {rendered_id}:")
                for task_name, task_value in instruction_map.items():
                    self._comment_block(lines, f"Task {task_name}.", indent + 2)
                    lines.append(f"{pad}    {_yaml_key(str(task_name))}:")
                    if not isinstance(task_value, dict):
                        lines[-1] += f" {self._line_value(task_value)}"
                        continue
                    self._comment_block(lines, "Task-level instruction text.", indent + 3)
                    lines.append(f"{pad}      instructions: {self._line_value(task_value.get('instructions'))}")
                    criteria = task_value.get("criteria") or {}
                    self._comment_block(lines, "Frozen label -> description; null passes instructions only.", indent + 3)
                    if not criteria:
                        lines.append(f"{pad}      criteria: {{}}")
                        continue
                    lines.append(f"{pad}      criteria:")
                    for label, description in criteria.items():
                        self._comment_block(lines, f"Label {label}.", indent + 4)
                        lines.append(f"{pad}        {_yaml_double_quoted(str(label))}: {self._line_value(description)}")
            return

        if children is not None:
            container = value if isinstance(value, dict) else {}
            lines.append(f"{pad}{key}:")
            dynamic_children = dict(children)
            if param.key == "task_losses" and self.raw_values.get("config_version") == 2:
                dynamic_children = {k: ConfigParam(f"task_losses.{k}", "str", v, f"Numeric metric for the {k} task.") for k, v in container.items()}
            for child_key, child_param in sorted(
                dynamic_children.items(),
                key=lambda kv: self._order(kv[0], param.key),
            ):
                self._emit(
                    lines,
                    section,
                    container,
                    child_key,
                    child_param,
                    groups,
                    indent + 1,
                )
            return

        if param.key == "dataset.tasks" and isinstance(value, dict) and value:
            lines.append(f"{pad}{key}:")
            for task_key, task_entry in value.items():
                self._comment_block(lines, f"{task_key} task", indent + 1)
                lines.append(f"{pad}  {_yaml_key(str(task_key))}:")
                if isinstance(task_entry, dict):
                    for field, field_value in task_entry.items():
                        comment = _TASK_FIELD_COMMENTS.get(field)
                        suffix = f"  # {comment}" if comment else ""
                        lines.append(
                            f"{pad}    {_yaml_key(str(field))}: "
                            f"{self._line_value(field_value)}{suffix}"
                        )
                else:
                    lines.append(
                        f"{pad}    {_yaml_key(str(task_key))}: {self._line_value(task_entry)}"
                    )
            return

        if (
            param.key == "algorithm.prompt.initial_instructions"
            and isinstance(value, list)
            and value
        ):
            lines.append(f"{pad}{key}:")
            for index, instruction_map in enumerate(value):
                if len(value) > 1:
                    self._comment_block(
                        lines,
                        f"Seed {index + 1}: one entry per selected task.",
                        indent + 1,
                    )
                for item_index, (task_key, instruction) in enumerate(instruction_map.items()):
                    prefix = f"{pad}- " if item_index == 0 else f"{pad}  "
                    lines.append(
                        f"{prefix}{_yaml_key(str(task_key))}: {self._line_value(instruction)}"
                    )
            return

        if value is _MISSING:
            value = self._fallback_default(param)
        lines.append(f"{pad}{key}: {self._line_value(value)}")

    # ------------------------------------------------------------------

    def _fallback_default(self, param: ConfigParam) -> Any:
        """Default for a schema key the raw_values tree no longer carries (the
        user wholesale-replaced an ancestor container)."""
        try:
            values = self.generator._default_values()
            return copy.deepcopy(values.get(param.key, param.default))
        except Exception:
            return copy.deepcopy(param.default)

    @staticmethod
    def _comment_block(lines: List[str], comment: str, indent: int) -> None:
        pad = "  " * indent
        for raw_line in comment.split("\n"):
            line = raw_line.strip()
            lines.append(f"{pad}# {line}" if line else f"{pad}#")

    # ------------------------------------------------------------------
    # Scalar rendering
    # ------------------------------------------------------------------

    def _line_value(self, value: Any) -> str:
        if value is None:
            return "null"
        if value is True:
            return "true"
        if value is False:
            return "false"
        if isinstance(value, str):
            return _quote_string(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float):
                if math.isinf(value):
                    return ".inf" if value > 0 else "-.inf"
                if math.isnan(value):
                    return ".nan"
            return repr(value)
        if isinstance(value, dict):
            if not value:
                return "{}"
            return json.dumps(value, separators=(",", ":"))
        if isinstance(value, (list, tuple)):
            items = [self._line_value(item) for item in value]
            return "[" + ", ".join(items) + "]"
        return _quote_string(str(value))


_INSTRUCTION_LIBRARY_COMMENT: str = (
    "Instruction library: seed integer keys or saved six-character hash IDs mapped to\n"
    "{task_name: {instructions, criteria}}. Plain-string instructions are rejected.\n"
    "criteria maps the task's frozen labels to descriptions; use null (or omit a label)\n"
    "to pass instructions only. Labels come from the task's mappings or output spec."
)


def prompt_config():
    """Build common prompt metadata and a numeric-ID instruction library."""
    return {"prompt": {
        "prefix": "", "skeleton": "", "task_output_mappings": {},
        "evaluation_directive": "Return the requested task outputs as JSON.",
        "task_output_formats": {}, "input_col_labels": {"input": "Input"},
        "initial_instruction": {0: {"target": {
            "instructions": "<Enter your instruction here for target>",
            "criteria": {"0": None, "1": None},
        }}},
    }}


def generate_prompt_config(filepath, overwrite=False, echo=True):
    """Write an algorithm-independent prompt template, refusing overwrite by default."""
    raw_values = prompt_config()
    comments = {
        "prefix": "Prompt prefix, rendered once and preserved in artifacts.",
        "skeleton": "Frozen prompt skeleton; independent of data-source metadata.",
        "task_output_mappings": "Prompt output label mappings.",
        "evaluation_directive": "Prompt evaluation directive.",
        "task_output_formats": "Per-task output format overrides; stored with the prompt, not the data source.",
        "input_col_labels": "Input column display labels; stored in exported prompts.",
        "initial_instruction": _INSTRUCTION_LIBRARY_COMMENT,
    }
    params = [ConfigParam("prompt", "dict", {}, "Shared prompt configuration.")]
    for key, value in raw_values["prompt"].items():
        params.append(ConfigParam(f"prompt.{key}", "any", value, comments[key]))
    target = os.path.abspath(os.path.expanduser(os.fspath(filepath)))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    rendered = _CommentingYamlEmitter(None, raw_values, params=params).render()
    with open(target, "w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(rendered)
    if echo:
        print(f"Config written to: {target}")
    return target


def dataset_config(mode="file"):
    """Build an algorithm-independent dataset and task-loss template."""
    mode = "huggingface" if mode == "hf" else mode
    if mode not in ("file", "huggingface"):
        raise ValueError("Dataset mode must be file or huggingface")
    setup = (
        {"path": {"train": "train.csv", "test": "test.csv", "infer": None}, "format": "csv", "data_dir": "data", "seed": 42}
        if mode == "file" else
        {"hf_id": "organization/dataset", "hf_config": None,
         "hf_split_configs": {}, "split_map": {"train": "train", "test": "test"},
         "hf_api_key": None, "require_login": False, "force_download": False,
         "data_dir": "data", "seed": 42}
    )
    return {"dataset": {"mode": mode, "name": "my_dataset",
            **({"path": {"infer": None}} if mode == "huggingface" else {}),
            "input_cols": ["input"], "tasks": {"target": {
                "task_name": "target", "task_description": "Describe the prediction task.",
                "gt_col": "target", "output_spec": {"type": "ordinal_int", "min_val": 0, "max_val": 1},
                "mappings": {}, "loss": "accuracy"}},
            "setup": setup, "train_size": None, "test_size": None,
            "val_size": None, "val_fraction": 0.2},
            "task_losses": {"target": "accuracy"}}


def generate_dataset_config(*, filepath, mode="file", overwrite=False, echo=True):
    """Write a dataset/task-loss template without selecting an algorithm."""
    raw_values = dataset_config(mode)
    params = []
    descriptions = {
        "dataset": "Dataset source, split preparation, and explicit task contracts.",
        "task_losses": "Per-task training loss metrics; keys must match dataset task names.",
        "mode": "Data source: file for local CSV/parquet or huggingface for Hub datasets.",
        "name": "Dataset identifier stored in run artifacts; no preset lookup.",
        "input_cols": "Input column names supplied to the predictor.",
        "tasks": "Task metadata keyed by task name; each task needs a ground-truth column and output specification.",
        "setup": "Mode-specific source preparation settings; paths are relative to this dataset YAML.",
        "path": "Logical split to local file path; provide train and test, optionally val.",
        "train": "Training source file, resolved relative to this dataset YAML.",
        "test": "Held-out test source file, resolved relative to this dataset YAML.",
        "infer": "Optional inference source file; null falls back to test. --data takes precedence.",
        "format": "Local source file format: csv or parquet.",
        "data_dir": "Prepared data/cache directory, relative to this dataset YAML.",
        "seed": "Deterministic split and sampling seed.",
        "train_size": "Optional maximum training rows; null retains all available rows.",
        "test_size": "Optional maximum test rows; null retains all available rows.",
        "val_size": "Optional held-out validation row count; null uses val_fraction.",
        "val_fraction": "Fraction of training rows held out when no explicit validation split exists.",
        "hf_id": "Hugging Face repository ID containing the dataset.",
        "hf_config": "Optional Hugging Face dataset configuration name.",
        "hf_split_configs": "Per-split Hugging Face configuration overrides.",
        "split_map": "Logical train/test/val names mapped to Hugging Face split expressions.",
        "hf_api_key": "Environment-variable name containing the Hub token; never put a token here.",
        "require_login": "Whether to log in with the configured Hub token before downloading.",
        "force_download": "Whether to refresh cached dataset downloads.",
        **_TASK_FIELD_COMMENTS,
        "type": "Output specification kind, such as ordinal_int or categorical.",
        "min_val": "Inclusive minimum valid ordinal output.",
        "max_val": "Inclusive maximum valid ordinal output.",
    }

    def describe(mapping, prefix=""):
        for key, value in mapping.items():
            dotted = f"{prefix}.{key}" if prefix else key
            params.append(ConfigParam(dotted, "any", value, descriptions.get(key,
                "Per-task metric name." if prefix == "task_losses" else f"Settings for task {key}.")))
            if isinstance(value, dict) and value:
                describe(value, dotted)

    describe(raw_values)
    target = os.path.abspath(os.path.expanduser(os.fspath(filepath)))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    rendered = _CommentingYamlEmitter(None, raw_values, params=params).render()
    with open(target, "w" if overwrite else "x", encoding="utf-8") as stream:
        stream.write(rendered)
    if echo:
        print(f"Config written to: {target}")
    return target
