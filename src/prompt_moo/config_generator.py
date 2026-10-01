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
* ``register_config_generator`` / ``get_config_generator`` — the lookup
  keyed by CLI algorithm name (the registry the CLI and runner use).

Per-algorithm subclasses are **colocated in their algorithm's module**
(``algorithm/opro.py`` defines ``OproConfigGenerator`` next to ``OPRO``)
and self-register at import time, so this module never imports
``prompt_moo.algorithm`` — no circular imports.
"""

import copy
import json
import math
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral, Real
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence, Tuple, Union
from morphic import Registry, Typed, normalize

from .config import LLM_CONFIGS

__all__ = [
    "ALGORITHM_GENERATORS",
    "AlgorithmConfigGenerator",
    "COMMON_CONFIG_PARAMS",
    "ConfigParam",
    "DefaultDataset",
     RunConfigContext",
    "get_config_generator",
    "register_config_generator",
]


# ---------------------------------------------------------------------------
# ConfigParam
# ---------------------------------------------------------------------------

VALID_TYPES = (
    "int",
    "float",
    "bool",
    "str",
    "list[str]",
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

    The generator does not need the real :class:`~prompt_moo.data_input.Dataset`
    — only the pieces that seed the emitted defaults (name, task names, and
    per-task metrics).  ``run`` resolves the actual registered dataset later.
    """

    name: str = "BRIGHTER"
    tasks: Tuple[str, ...] = ("anger", "fear", "joy", "sadness", "surprise")
    default_metric: str = "accuracy"
    train_size: Optional[int] = 2768
    test_size: Optional[int] = 2767


# ---------------------------------------------------------------------------
# Common parameter schema (CLI_DESIGN.md sec. 4.1)
# ---------------------------------------------------------------------------
# Ordered: the emitter renders sections in declaration order and keys within
# a section in first-declaration order.  ``llm:`` per-role defaults mirror the
# DeepSeek entry of ``LLM_CONFIGS`` in ``src/prompt_moo/config.py``.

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
                comment="Number of optimization steps after the step-0 "
                "baseline evaluation.",
            ),
            ConfigParam(
                key="run.batch_size",
                type="int",
                default=32,
                comment="Training samples drawn per step for loss/fitness "
                "computation.",
            ),
            ConfigParam(
                key="run.eval_every",
                type="int",
                default=1,
                comment="Evaluate on the test split every N optimization "
                "steps.",
            ),
            ConfigParam(
                key="run.eval_batch_size",
                type="any",
                default=160,
                comment="Test samples per evaluation; null = the full test "
                "split.",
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
                key="run.eval_initial_prompt",
                type="bool",
                default=True,
                comment="Evaluate the initial prompt as the step-0 baseline.",
            ),
            ConfigParam(
                key="run.eval_first_step",
                type="bool",
                default=True,
                comment="Evaluate after the first optimization step.",
            ),
            ConfigParam(
                key="run.eval_last_step",
                type="bool",
                default=True,
                comment="Evaluate after the final optimization step.",
            ),
            ConfigParam(
                key="run.use_fixed_training_batch",
                type="bool",
                default=False,
                comment="Reuse one fixed training batch across all steps "
                "(cross-step comparability; OPRO/GPO/EmoPrompt force true).",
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
                default="BRIGHTER",
                comment="Name registered via `promptmoo --register-dataset=...`.",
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
                "eval_step_*.parquet, AGENTS.md).  Defaults to "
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


def _flatten(config: dict, prefix: str = "") -> Dict[str, Any]:
    """Flatten a nested config tree into a ``dotted_key -> value`` dict.

    Sequences are treated as leaf values (their elements cannot be addressed
    individually by the schema).
    """
    flat: Dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


# ---------------------------------------------------------------------------
# RunConfigContext — the materialized inputs build_algorithm consumes
# ---------------------------------------------------------------------------


@dataclass
class RunConfigContext:
    """Everything ``build_algorithm`` needs that comes from the run-time
    environment rather than the YAML config (CLI_DESIGN.md sec. 3.4).

    Attributes:
        builder: The :class:`~prompt_moo.algo_builder.AlgorithmBuilder`
            instance the runner created.
        llms: Role-keyed LLM pools from ``builder.build_llms(...)``
            (keys ``task_model``/``optimizer_model``/``gradient_model``/
            ``loss_model``, as in ``expt/run_demo.py``).
        tasks: Selected :class:`~prompt_moo.data_structures.Task` list.
        dataset: The resolved dataset instance (already ``setup()`` by the
            runner).
        initial_prompt: The single starting
            :class:`~prompt_moo.prompt_template.PromptTemplate`.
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


# ---------------------------------------------------------------------------
# AlgorithmConfigGenerator
# ---------------------------------------------------------------------------


class AlgorithmConfigGenerator(Typed, Registry):
    """Abstract base of the config hierarchy (CLI_DESIGN.md sec. 3.3).

    Subclasses declare the ``algorithm:`` parameter block (an ordered
    :class:`ConfigParam` list), per-algorithm paper defaults that override
    the common blocks, and the ``build_algorithm`` constructor wiring.
    Every subclass self-registers at import time with
    :func:`register_config_generator`.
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

        # run: block overrides (num_candidates, use_fixed_training_batch...)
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
    ) -> Dict[str, Any]:
        """Materialize the complete default config tree.

        Args:
            run_name: Value for ``run.name`` (the CLI's ``-run_name``);
                ``output.dir`` follows it as ``outputs/<run_name>``.
            dataset_name: Value for ``dataset.name``; also used in the
                default ``run.name``.
        """
        config: Dict[str, Any] = {}
        values = cls._default_values()
        if dataset_name:
            values["dataset.name"] = dataset_name
            values["run.name"] = f"{cls.algo_name}_{dataset_name}_run"
        if run_name:
            values["run.name"] = run_name
        values["output.dir"] = os.path.join("outputs", values["run.name"])

        for param in cls.params:
            _deep_set(config, param.key, copy.deepcopy(values[param.key]))

        return cls._finalize_defaults(config)

    @classmethod
    def _finalize_defaults(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """Post-processing hook for the generated defaults.

        The base implementation is a no-op; subclasses may override (e.g.
        EmoPrompt syncs ``algorithm.num_steps`` with ``run.steps``).
        """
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
            if param.type in ("dict", "list[dict]"):
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    raise ValueError(
                        f"Invalid JSON for {param.key!r}: {raw!r}."
                    ) from None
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
        if param.type == "list[dict]":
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
    def apply_overrides(
        cls,
        config: Dict[str, Any],
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate and merge raw overrides onto a config tree.

        Unknown keys raise ``ValueError`` (suggesting the closest schema
        match); known keys are coerced by their schema type.  Nonexistent
        (but schema-declared) target leaves are tolerated so partial trees
        built by the runner validate.
        """
        if not overrides:
            return config
        schema = cls.schema_keys()
        for key, raw in overrides.items():
            param = schema.get(key)
            if param is None:
                close = _closest_key(key, list(schema.keys()))
                hint = f" — did you mean {close!r}?" if close else ""
                raise ValueError(
                    f"Unknown parameter {key!r} for algorithm "
                    f"{cls.algo_name!r}{hint}."
                )
            _deep_set(config, param.key, copy.deepcopy(cls.coerce_value(param, raw)))
        return config

    # ------------------------------------------------------------------
    # Validation (run time; used by AlgorithmCLIRunner)
    # ------------------------------------------------------------------

    @classmethod
    def validate(cls, config: Dict[str, Any]) -> None:
        """Strict schema validation of a loaded config tree.

        Unknown keys (including unknown nested leaves) and missing required
        parameters raise ``ValueError``; known values are type-coerced and
        type-checked in place.  The ``algo_name`` key must match the
        generator.  ``validate`` mutates ``config`` with coerced values.
        """
        if not isinstance(config, dict):
            raise ValueError("Config root must be a mapping.")
        if config.get("algo_name") not in (cls.algo_name, *cls.aliases):
            raise ValueError(
                f"algo_name mismatch: config declares {config.get('algo_name')!r} "
                f"but the generator is {cls.algo_name!r}."
            )

        schema = cls.schema_keys()
        existing = _flatten(config)
        known = set(schema.keys())
        for path in existing:
            if path in known:
                continue
            # allow child keys under any schema-declared container
            if any(path.startswith(prefix + ".") for prefix in known):
                continue
            raise ValueError(f"Unknown config key: {path!r}.")

        for key, param in schema.items():
            # required params must be present and non-null
            if param.required and (key not in existing):
                raise ValueError(
                    f"Missing required parameter {key!r} "
                    f"({param.comment})"
                )
            if key in existing:
                coerced = cls.coerce_value(param, existing[key])
                if coerced is not None or param.required:
                    cls._validate_native(param, coerced)
                _deep_set(config, key, coerced)

        cls._validate_cross(config)

    @classmethod
    def _validate_cross(cls, config: Dict[str, Any]) -> None:
        """Cross-field rules for the shared schema (CLI_DESIGN.md 4.1.4).

        ``api_base`` and ``endpoint_env_vars`` are user-supplied: when the
        ``llm.family_config`` block is present they MUST be non-null; when
        the block is deleted, ``llm.family`` selects the ``LLM_CONFIGS``
        fallback entry and nothing is required.
        """
        family_config = (config.get("llm") or {}).get("family_config")
        if not family_config:
            return
        for field, label in (
            ("api_base", "llm.family_config.api_base"),
            ("endpoint_env_vars", "llm.family_config.endpoint_env_vars"),
        ):
            if not family_config.get(field):
                raise ValueError(
                    f"{label} is required when the llm.family_config block "
                    "is present — fill it in, or delete the block to use "
                    "llm.family (LLM_CONFIGS fallback registry)."
                )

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

        config = self.default_config(
            run_name=run_name, dataset_name=dataset_name
        )
        self.apply_overrides(config, overrides)

        if filepath:
            target = os.path.abspath(os.path.expanduser(filepath))
        else:
            target = os.path.abspath(
                os.path.join(os.getcwd(), "configs", f"{run_name}.yaml")
            )

        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        rendered = _CommentingYamlEmitter(self, config).render()
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(rendered)

        if echo:
            print(f"Config written to: {target}")

        return target

    # ------------------------------------------------------------------
    # Run-side construction (CLI_DESIGN.md sec. 3.3 responsibility 5)
    # ------------------------------------------------------------------

    def _training_kwargs(
        self, config: Dict[str, Any], ctx: RunConfigContext
    ) -> Dict[str, Any]:
        """Base-class fields shared by every algorithm constructor."""
        run = config["run"]
        return {
            "tasks": ctx.tasks,
            "steps": run["steps"],
            "batch_size": run["batch_size"],
            "loss_batch_size": run["loss_batch_size"],
            "gradient_batch_size": run["gradient_batch_size"],
            "eval_every": run["eval_every"],
            "eval_batch_size": run["eval_batch_size"],
            "eval_initial_prompt": run["eval_initial_prompt"],
            "eval_first_step": run["eval_first_step"],
            "eval_last_step": run["eval_last_step"],
            "num_task_demonstrations": run["num_task_demonstrations"],
            "num_candidates": run["num_candidates"],
            "use_fixed_training_batch": run["use_fixed_training_batch"],
            "name": run["name"],
            "verbosity": run["verbosity"],
            "substep_delay": run["substep_delay"],
        }

    def _temperature_kwargs(
        self, config: Dict[str, Any], roles: Sequence[str]
    ) -> Dict[str, Any]:
        """Per-role ``*_llm_temperature`` constructor fields from
        ``llm.temperatures``."""
        temps = config["llm"]["temperatures"]
        fields = {
            "task": "task_llm_temperature",
            "optimizer": "optimizer_llm_temperature",
            "gradient": "gradient_llm_temperature",
            "loss": "loss_llm_temperature",
        }
        return {fields[r]: temps.get(r) for r in roles}

    def _resolve_task_losses(
        self, config: Dict[str, Any], ctx: RunConfigContext
    ) -> Dict[str, str]:
        """Merge the YAML ``task_losses`` over the dataset defaults.

        Precedence: per-task YAML entries win; selected tasks missing from
        the YAML fall back to the dataset's ``task_losses`` ClassVar (via
        the builder); entries for unselected tasks are dropped.
        """
        selected = {task.task_name for task in ctx.tasks}
        yaml_losses = {
            name: str(metric)
            for name, metric in (config.get("task_losses") or {}).items()
            if name in selected
        }
        if len(yaml_losses) < len(selected):
            try:
                defaults = dict(ctx.builder.get_task_losses(tasks=ctx.tasks))
            except Exception:
                defaults = {}
            for name in selected:
                if name not in yaml_losses and name in defaults:
                    yaml_losses[name] = defaults[name]
        return yaml_losses

    @abstractmethod
    def build_algorithm(
        self, config: Dict[str, Any], ctx: RunConfigContext
    ) -> Any:
        """Construct the algorithm instance from a validated config tree.

        Subclasses own the quirks (CLI_DESIGN.md sec. 3.3): TextGrad forces
        ``loss_batch_size = gradient_batch_size = 1`` and requires
        ``validation_metric``; EmoPrompt requires ``num_steps`` and forces
        ``use_fixed_training_batch=True``; OPRO/GPO pass only the task and
        optimizer LLMs.
        """


def _closest_key(key: str, candidates: Sequence[str]) -> Optional[str]:
    """Best schema-key suggestion for an unknown override (difflib)."""
    import difflib

    matches = difflib.get_close_matches(key, candidates, n=1, cutoff=0.5)
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Registry: CLI name -> generator class
# ---------------------------------------------------------------------------

ALGORITHM_GENERATORS: Dict[str, "AlgorithmConfigGenerator"] = {}


def register_config_generator(
    name: str, generator_cls, aliases: Sequence[str] = ()
) -> None:
    """Register a generator class under its CLI name (+ aliases)."""
    ALGORITHM_GENERATORS[name] = generator_cls
    for alias in aliases:
        ALGORITHM_GENERATORS.setdefault(alias, generator_cls)


def get_config_generator(name: str) -> "AlgorithmConfigGenerator":
    """Look a generator up by CLI name; ``KeyError`` for unknown names."""
    try:
        return ALGORITHM_GENERATORS[name]
    except KeyError:
        known = ", ".join(sorted(set(ALGORITHM_GENERATORS)))
        raise KeyError(
            f"Unknown algorithm {name!r}. Known: {known}."
        ) from None


# ---------------------------------------------------------------------------
# Commenting YAML emitter
# ---------------------------------------------------------------------------

_BANNER = "=" * 69

_SECTION_HEADERS: Dict[str, str] = {
    "meta": "meta",
    "run": "run: loop and evaluation control",
    "prompt": "prompt: starting prompt(s)",
    "dataset": "dataset: registered data source and split sizes",
    "llm": "llm: family, per-role models, limits",
    "task_losses": "task_losses: per-task numeric metric",
    "output": "output: artifacts",
    "algorithm": "algorithm",
}

_SECTION_DESCRIPTIONS: Dict[str, str] = {
    "run": "Loop and evaluation control block.",
    "prompt": "Starting prompt(s) block.",
    "dataset": "Registered data source and split sizes.",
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


class _CommentingYamlEmitter:
    """Single-use renderer: schema params (declaration order) + config tree
    -> commented YAML text.

    Every documentable key gets its own ``#`` comment block directly above,
    guaranteeing the spec's core requirement: *every variable in the emitted
    YAML carries an explanatory comment*.  Non-empty mapping leaves are
    emitted as JSON (which is valid YAML flow style).
    """

    def __init__(
        self, generator: AlgorithmConfigGenerator, config: Dict[str, Any]
    ):
        self.generator = generator
        self.config = config
        self._decl_idx = {
            param.key: idx for idx, param in enumerate(generator.params)
        }

    # ------------------------------------------------------------------

    def render(self) -> str:
        gen = self.generator
        lines: List[str] = [
            f"# {_BANNER}",
            f"# PromptMOO single-run configuration — {gen.algo_name}",
            "# Generated by: promptmoo",
            f"#   generate-configs -{gen.algo_name} --default",
            "# Every parameter below carries a comment describing its purpose.",
            "# Edit values freely; unknown keys are rejected by `promptmoo run`.",
            f"# {_BANNER}",
            "",
        ]

        # Group the schema by (section, parent dotted path).  Sections render
        # in first-declaration order and keys within a parent in
        # first-declaration order.
        sections: List[str] = []
        groups: Dict[Tuple[str, str], Dict[str, ConfigParam]] = {}
        for param in gen.params:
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
                self._emit(lines, section, self.config, key, param, groups)

        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------

    def _section_anchor(self, section: str) -> ConfigParam:
        """The (possibly synthetic) param describing a section's root key."""
        for param in self.generator.params:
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

        self._comment_block(lines, param.comment, indent)

        if children is not None:
            container = value if isinstance(value, dict) else {}
            lines.append(f"{pad}{key}:")
            for child_key, child_param in sorted(
                children.items(),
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

        if value is _MISSING:
            value = self._fallback_default(param)
        lines.append(f"{pad}{key}: {self._line_value(value)}")

    # ------------------------------------------------------------------

    def _fallback_default(self, param: ConfigParam) -> Any:
        """Default for a schema key the config tree no longer carries (the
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