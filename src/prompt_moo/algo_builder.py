import os
from typing import Any, Dict, List, Optional

from morphic import validate
from slowburn import create_llm, CostLimit
from concurry import RateLimit, RateLimitAlgorithm

from prompt_moo.config import LLM_CONFIGS, promptmoo_config
from prompt_moo.data_input import Dataset
from prompt_moo.data_structures import Task
from prompt_moo.prompt_template import PromptTemplate
from prompt_moo.task_output_spec import collective_output_noun


WINDOW_5H = 5 * 3600
WINDOW_1W = 7 * 86400
QWEN_NO_THINK_SUFFIX = "\n/no_think"


def _require_env(name: str) -> str:
    v = os.getenv(name)
    if not v:
        raise ValueError(f"Missing env var: {name}")
    return v


def _endpoint_with_limits(*, endpoint_id, api_key, max_calls_5h, max_calls_1w, budget_5h_usd, max_concurrent):
    return {
        "endpoint_id": endpoint_id,
        "api_key": api_key,
        "limits": dict(
            requests=[
                RateLimit(key="requests", capacity=max_calls_5h, window=WINDOW_5H, algorithm=RateLimitAlgorithm.GCRA),
                RateLimit(key="requests", capacity=max_calls_1w, window=WINDOW_1W, algorithm=RateLimitAlgorithm.GCRA),
            ],
            budget=[
                CostLimit(budget_usd=budget_5h_usd, window=WINDOW_5H, algorithm=RateLimitAlgorithm.GCRA),
            ],
            concurrency=max_concurrent,
        ),
    }


def build_balancing_pool_from_config(
    *,
    preset_cfg: dict,
    role: str,
    model_name: str,
    max_tokens: int,
    timeout: float,
    temperature: float,
    max_calls_5h: int,
    max_calls_1w: int,
    budget_5h_usd: float,
    max_concurrent: int,
):
    """Build a load-balanced slowburn pool.

    All per-role tuning values (``max_tokens``, ``timeout``, ``temperature``,
    and the endpoint/cost limits) are resolved by the caller and passed in
    explicitly, so this function contains no hardcoded defaults.

    Args:
        preset_cfg: The full ``LLM_CONFIGS`` entry for the family.
        role: Role key (used to look up the model config).
        model_name: Resolved model name for this role.
        max_tokens: Resolved max output tokens.
        timeout: Resolved per-call timeout.
        temperature: Resolved sampling temperature.
        max_calls_5h / max_calls_1w / budget_5h_usd / max_concurrent:
            Resolved endpoint limits applied to every endpoint.
    """
    # Validate the role here as well as in ``create_role_llm`` because this
    # helper remains part of the low-level construction API.
    if role not in _ROLES:
        raise ValueError(f"Unknown role: {role!r}. Options: {list(_ROLES)}")

    endpoints = [
        _endpoint_with_limits(
            endpoint_id=env_name,
            api_key=_require_env(env_name),
            max_calls_5h=max_calls_5h,
            max_calls_1w=max_calls_1w,
            budget_5h_usd=budget_5h_usd,
            max_concurrent=max_concurrent,
        )
        for env_name in preset_cfg.get("endpoint_env_vars", [])
    ]

    litellm_params = {"extra_body": {"reasoning": {"enabled": False}}}

    return create_llm(
        model=model_name,
        api_base=preset_cfg.get("api_base"),
        endpoints=endpoints,
        load_balancing=preset_cfg.get("load_balancing", "RoundRobin"),
        litellm_params=litellm_params,
        max_tokens=max_tokens,
        timeout=timeout,
        temperature=temperature,
    )


def _detect_reasoning_family(model_name: str) -> Optional[str]:
    if "/qwen/" in model_name:
        return "qwen"
    if "/openai/" in model_name:
        return "openai"
    if "/anthropic/" in model_name:
        return "anthropic"
    return None


def _get_prompt_suffix(*, model_name: str, reasoning: bool) -> str:
    if not reasoning and _detect_reasoning_family(model_name) == "qwen":
        return QWEN_NO_THINK_SUFFIX
    return ""


def _stamp_prompt_suffix(llm, *, model_name: str, reasoning: bool) -> None:
    suffix = _get_prompt_suffix(model_name=model_name, reasoning=reasoning)
    try:
        object.__setattr__(llm, "_prompt_suffix", suffix)
    except Exception:
        pass


def _register_model_cost(config: dict, role: str) -> None:
    """Register per-model costs for one role with ``litellm``.

    Called at the start of each ``create_*_llm`` factory so that
    cost-tracking callbacks see the correct pricing regardless of whether
    the pool is built individually or via ``LLMBuilder``.

    Roles whose config is a plain string (no cost metadata) or that omit
    either cost field are skipped.

    Args:
        config: The full ``LLM_CONFIGS`` entry for a family.
        role: One of ``"task_model"``, ``"optimizer_model"``,
            ``"gradient_model"``, ``"loss_model"``.
    """
    role_cfg = config.get(role)
    if not isinstance(role_cfg, dict):
        return
    model_name = role_cfg.get("name")
    if not model_name:
        return
    input_cost = role_cfg.get("input_cost_per_token")
    output_cost = role_cfg.get("output_cost_per_token")
    if input_cost is None or output_cost is None:
        return
    import litellm  # local import to avoid hard dep at module level

    litellm.register_model(
        {
            model_name: {
                "input_cost_per_token": input_cost,
                "output_cost_per_token": output_cost,
            }
        }
    )


_ROLES = ("task_model", "optimizer_model", "gradient_model", "loss_model")


# Field names that can be provided per-role in ``LLM_CONFIGS`` and, when
# absent or ``None``, fall back to ``promptmoo_config.defaults.<role_short>_<field>``.
_LOCAL_ROLE_FIELDS = (
    "max_tokens",
    "timeout",
    "temperature",
    "max_calls_5h",
    "max_calls_1w",
    "budget_5h_usd",
    "max_concurrent",
)


def _resolve_role_field(*, config: dict, role_short: str, field: str) -> Any:
    """Resolve a per-role tuning value: config role dict, then global defaults.

    Precedence (highest first):
    1. Family-level ``config[f"{role}_model"][field]`` (or ``config[role]``).
    2. ``promptmoo_config.defaults.<role_short>_<field>``.

    The role config value wins when it is present and not ``None``.
    """
    role_key = f"{role_short}_model"
    role_cfg = config.get(role_key)
    if isinstance(role_cfg, dict) and role_cfg.get(field) is not None:
        return role_cfg[field]

    defaults = promptmoo_config.defaults
    return getattr(defaults, f"{role_short}_llm_{field}")


def _resolve_role_model_name(config: dict, role: str) -> str:
    """Resolve the model name for one role from a family config.

    Prefers ``config[f"{role_short}_model"]`` (a plain model-name string or
    a dict with a ``name`` key); falls back to the family-level ``role``
    key (plain string or dict).  Raises ``ValueError`` when the role has no
    resolvable model name.
    """
    role_short = role.replace("_model", "")
    role_cfg = config.get(f"{role_short}_model")
    if isinstance(role_cfg, str):
        return role_cfg
    model_name = (role_cfg or config.get(role) or {}).get("name")
    if not model_name:
        raise ValueError(
            f"LLM family config has no resolvable model name for role "
            f"{role!r}: set '{role_short}_model' to a model-name string or "
            f"a dict with a 'name' key."
        )
    return model_name


def _validate_family_config(config: dict) -> None:
    """Validate an arbitrary LLM family config dict.

    ``LLM_CONFIGS`` in ``prompt_moo.config`` is only a fallback registry of
    known families: any config dict may be passed directly (e.g. to
    ``AlgorithmBuilder(llm_family_config=...)`` or
    ``create_role_llm(family_config=...)``) as long as it carries the
    family-level fields the pool builder consumes and a resolvable model
    name for every role.

    Missing or ``None`` per-role tuning fields (max_tokens, timeouts,
    limits, ...) are NOT an error — they fall back to
    ``promptmoo_config.defaults``.
    """
    if not isinstance(config, dict):
        raise ValueError(
            f"LLM family config must be a dict, got {type(config).__name__!r}."
        )

    api_base = config.get("api_base")
    if not isinstance(api_base, str) or not api_base.strip():
        raise ValueError(
            "LLM family config is missing a non-empty 'api_base' string."
        )

    endpoints = config.get("endpoint_env_vars")
    if (
        not isinstance(endpoints, (list, tuple))
        or len(endpoints) == 0
        or not all(isinstance(e, str) and e for e in endpoints)
    ):
        raise ValueError(
            "LLM family config is missing a non-empty 'endpoint_env_vars' "
            "list of API-key env-var names."
        )

    for role in _ROLES:
        _resolve_role_model_name(config, role)


def create_role_llm(
    *,
    llm: Optional[str] = None,
    role: str,
    reasoning: bool = False,
    temperature: Optional[float] = None,
    family_config: Optional[dict] = None,
) -> Any:
    """Build an LLM pool for a single role.

    The family config is resolved with this precedence:

    1. ``family_config`` — an arbitrary config dict passed directly.
       ``LLM_CONFIGS`` in ``prompt_moo.config`` is only a fallback registry,
       so unknown families never need to be registered in ``config.py``.
    2. ``LLM_CONFIGS[llm]`` — the known-family fallback lookup by name.

    Every tuning value (model name, ``max_tokens``, ``timeout``,
    ``temperature``, and the endpoint/cost limits) is then resolved with
    this precedence:

    1. Explicit ``temperature`` argument (algorithm-level override).
    2. The role config in the family config (``{role_short}_model``).
    3. ``promptmoo_config.defaults.<role_short>_llm_*``.

    If a per-role config field is missing or ``None``, the global
    ``promptmoo_config.defaults`` value is used (e.g. role configs that are a
    plain model-name string get every limit from defaults).

    Args:
        llm: Key into ``LLM_CONFIGS`` (e.g. ``"DeepSeek"``).  Ignored when
            ``family_config`` is provided.
        role: One of ``"task_model"``, ``"optimizer_model"``,
            ``"gradient_model"``, ``"loss_model"``.
        reasoning: Unused; the family-level ``config.get("reasoning")`` flag
            is authoritative.
        temperature: Explicit temperature override (highest precedence).
        family_config: Optional arbitrary family config dict (takes
            precedence over the ``LLM_CONFIGS`` fallback lookup).

    Returns:
        A slowburn LLM pool configured for the given role.

    Raises:
        ValueError: If neither ``family_config`` nor a known ``llm`` is
            given, if ``role`` is unknown, or if the family config fails
            validation (see ``_validate_family_config``).
    """
    if role not in _ROLES:
        raise ValueError(f"Unknown role: {role!r}. Options: {list(_ROLES)}")

    if family_config is not None:
        config = family_config
    elif llm is not None and llm in LLM_CONFIGS:
        config = LLM_CONFIGS[llm]
    elif llm is not None:
        raise ValueError(
            f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}. "
            f"Pass family_config=... to use an arbitrary config dict."
        )
    else:
        raise ValueError(
            "create_role_llm requires llm=... (a key in LLM_CONFIGS) or "
            "family_config=... (an arbitrary config dict)."
        )

    _validate_family_config(config)

    role_short = role.replace("_model", "")
    _register_model_cost(config, role)
    model_name = _resolve_role_model_name(config, role)

    # Family-level per-role overrides for the tuning knobs.
    resolved = {
        field: _resolve_role_field(config=config, role_short=role_short, field=field)
        for field in _LOCAL_ROLE_FIELDS
        if field != "temperature"
    }

    # Temperature: explicit arg > role config > defaults.
    if temperature is not None:
        resolved_temperature = temperature
    else:
        resolved_temperature = _resolve_role_field(
            config=config, role_short=role_short, field="temperature"
        )

    reasoning = config.get("reasoning", False)

    pool = build_balancing_pool_from_config(
        preset_cfg=config,
        role=role,
        model_name=model_name,
        max_tokens=resolved["max_tokens"],
        timeout=resolved["timeout"],
        temperature=resolved_temperature,
        max_calls_5h=resolved["max_calls_5h"],
        max_calls_1w=resolved["max_calls_1w"],
        budget_5h_usd=resolved["budget_5h_usd"],
        max_concurrent=resolved["max_concurrent"],
    )
    _stamp_prompt_suffix(pool, model_name=model_name, reasoning=reasoning)
    return pool


# ---------------------------------------------------------------------------
# Private prompt-construction helpers
# ---------------------------------------------------------------------------


@validate
def _build_prompt_skeleton(*, dataset: Dataset, tasks: List[Task]) -> str:
    """Build the frozen prompt skeleton for ``tasks``."""
    task_output_specs: Dict[str, Any] = dataset.task_output_specs
    evaluation_directive: str = dataset.evaluation_directive

    if len(evaluation_directive) == 0:
        if len(dataset.prompt_prefix) > 0:
            evaluation_directive = dataset.prompt_prefix
        else:
            raise ValueError(
                f"Dataset {dataset.dataset_name!r} has empty evaluation_directive. "
                "Define it as a ClassVar on the Dataset subclass."
            )

    if len(task_output_specs) == 0:
        task_output_formats: Dict[str, str] = dataset.task_output_formats
        if len(task_output_formats) == 0:
            raise ValueError(
                f"Dataset {dataset.dataset_name!r} has empty task_output_specs "
                "and task_output_formats. Define task_output_specs."
            )
        for task in tasks:
            if task.task_name not in task_output_formats:
                raise ValueError(
                    f"Task '{task.task_name}' not found in task_output_formats "
                    f"for dataset '{dataset.dataset_name}'"
                )
        output_noun_plural: str = "values"
    else:
        for task in tasks:
            if task.task_name not in task_output_specs:
                raise ValueError(
                    f"Task '{task.task_name}' not found in task_output_specs "
                    f"for dataset '{dataset.dataset_name}'"
                )
        output_noun_plural = collective_output_noun(
            {task.task_name: task_output_specs[task.task_name] for task in tasks}
        )

    skeleton: str = (
        f"{evaluation_directive.strip()}"
        "\nUse the Instructions below to perform your evaluation. "
        f"Output a JSON with the requested {output_noun_plural}. "
        "Do NOT include reasoning or explanations.\n"
    )

    task_output_mappings = getattr(dataset, "task_output_mappings", None)
    if isinstance(task_output_mappings, dict) and len(task_output_mappings) > 0:
        mapping_lines: List[str] = []
        for task in tasks:
            mapping = task_output_mappings.get(task.task_name)
            if not isinstance(mapping, dict):
                continue
            ordered_pairs = sorted(mapping.items(), key=lambda item: item[1])
            mapping_text = ", ".join(
                f"{code} = {label}" for label, code in ordered_pairs
            )
            mapping_lines.append(f"- {task.task_name}: {mapping_text}.")

        if len(mapping_lines) > 0:
            skeleton += (
                "\nUse the following fixed label-to-integer mappings for the task outputs:\n"
                + "\n".join(mapping_lines)
                + "\n"
            )

    return skeleton


@validate
def _build_task_output_formats(
    *, dataset: Dataset, tasks: List[Task]
) -> Dict[str, str]:
    """Build per-task output formats for a prompt template."""
    task_output_specs: Dict[str, Any] = dataset.task_output_specs
    if len(task_output_specs) > 0:
        result: Dict[str, str] = {}
        for task in tasks:
            if task.task_name not in task_output_specs:
                raise ValueError(
                    f"Task '{task.task_name}' not found in task_output_specs "
                    f"for dataset '{dataset.dataset_name}'"
                )
            result[task.task_name] = task_output_specs[task.task_name].format_str
        return result

    task_output_formats: Dict[str, str] = dataset.task_output_formats
    if len(task_output_formats) == 0:
        raise ValueError(
            f"Dataset {dataset.dataset_name!r} has empty task_output_specs "
            "and task_output_formats. Define task_output_specs."
        )
    result = {}
    for task in tasks:
        if task.task_name not in task_output_formats:
            raise ValueError(
                f"Task '{task.task_name}' not found in task_output_formats "
                f"for dataset '{dataset.dataset_name}'"
            )
        result[task.task_name] = task_output_formats[task.task_name]
    return result


@validate
def _get_initial_prompt(*, dataset: Dataset, tasks: List[Task]) -> PromptTemplate:
    """Build the initial prompt for ``tasks``."""
    return PromptTemplate(
        skeleton=_build_prompt_skeleton(dataset=dataset, tasks=tasks),
        instruction={task.task_name: task.task_instruction for task in tasks},
        tasks=tasks,
        input_col_labels=dataset.input_col_labels,
        task_output_formats=_build_task_output_formats(dataset=dataset, tasks=tasks),
    )


@validate
def _get_task_losses(
    *, dataset: Dataset, tasks: Optional[List[Task]] = None
) -> Dict[str, str]:
    """Get task losses, optionally filtered to ``tasks``."""
    all_losses = dataset.task_losses
    if len(all_losses) == 0:
        raise ValueError(
            f"Dataset {dataset.dataset_name!r} has empty task_losses. "
            "Define it as a ClassVar on the Dataset subclass."
        )
    if tasks is None:
        return all_losses
    task_names = {task.task_name for task in tasks}
    return {name: loss for name, loss in all_losses.items() if name in task_names}


@validate
def _get_seed_population(
    *, dataset: Dataset, population: Optional[List[Dict[str, str]]]
) -> List[Dict[str, str]]:
    """Return explicit seeds or the matching dataset-owned default seeds."""
    if population is not None:
        if len(population) == 0:
            raise ValueError("population must contain at least one prompt")
        return population

    dataset_name = dataset.dataset_name
    if dataset_name == "SummEval":
        from dataset.summeval import _SUMMEVAL_SEED_PROMPT

        return _SUMMEVAL_SEED_PROMPT
    if dataset_name == "WildGuard":
        from dataset.wildguard import _WILDGUARD_SEED_PROMPT

        return _WILDGUARD_SEED_PROMPT
    if dataset_name == "BRIGHTER":
        from dataset.brighter import _BRIGHTER_SEED_PROMPT

        return _BRIGHTER_SEED_PROMPT
    raise NotImplementedError(
        f"No default seed prompts are defined for dataset {dataset_name!r}. "
        "Pass population explicitly."
    )


@validate
def _initialize_prompt_population(
    n: int,
    *,
    dataset: Dataset,
    population: Optional[List[Dict[str, str]]] = None,
    tasks: Optional[List[Task]] = None,
) -> List[PromptTemplate]:
    """Build ``n`` prompt templates from explicit or dataset-owned seeds."""
    if n <= 0:
        raise ValueError(f"initialize_prompt_population: n must be > 0, got {n}.")

    selected_tasks = tasks if tasks is not None else dataset.tasks
    seeds = _get_seed_population(dataset=dataset, population=population)
    skeleton = _build_prompt_skeleton(dataset=dataset, tasks=selected_tasks)
    task_output_formats = _build_task_output_formats(
        dataset=dataset, tasks=selected_tasks
    )

    result: List[PromptTemplate] = []
    for index in range(n):
        seed = seeds[index % len(seeds)]
        instruction = {
            task.task_name: seed[task.task_name] for task in selected_tasks
        }
        result.append(
            PromptTemplate(
                skeleton=skeleton,
                instruction=instruction,
                tasks=list(selected_tasks),
                input_col_labels=dataset.input_col_labels,
                task_output_formats=dict(task_output_formats),
            )
        )
    return result


@validate
def _get_single_task_prompt(*, dataset: Dataset, task: Task) -> PromptTemplate:
    """Build the initial prompt for one task."""
    return PromptTemplate(
        skeleton=_build_prompt_skeleton(dataset=dataset, tasks=[task]),
        instruction={task.task_name: task.task_instruction},
        tasks=[task],
        input_col_labels=dataset.input_col_labels,
    )


# ---------------------------------------------------------------------------
# AlgorithmBuilder – unified entry-point for LLMs, prompts, and populations
# ---------------------------------------------------------------------------
class AlgorithmBuilder:
    """Build everything an optimization algorithm needs to run.

    Consolidates the LLM-construction helpers (formerly ``LLMBuilder``) with
    the prompt-construction helpers so that a single object can assemble the
    full set of inputs for an algorithm run:

    - ``build_llms()`` — all four role LLM pools (task/optimizer/gradient/loss).
    - ``build_prompt_skeleton()`` — frozen prompt skeleton from the dataset.
    - ``get_initial_prompt()`` — the starting ``PromptTemplate``.
    - ``get_task_losses()`` — per-task loss metric names.
    - ``initialize_prompt_population()`` — seed population for EvoPrompt.
    - ``get_single_task_prompt()`` — single-task ``PromptTemplate``.

    Usage::

        builder = AlgorithmBuilder(llm_family="DeepSeek", dataset=dataset)
        llms = builder.build_llms()
        initial_prompt = builder.get_initial_prompt()
        losses = builder.get_task_losses()

    The builder also registers per-model costs with ``litellm`` so that
    cost-tracking callbacks see the correct pricing.

    Parameters
    ----------
    llm_family : Optional[str]
        Key into ``LLM_CONFIGS`` (e.g. ``"DeepSeek"``, ``"claude4.6"``).
        May be omitted when only the prompt-construction helpers are
        needed; ``build_llms()`` raises ``ValueError`` if invoked without
        an LLM family or family config.
    llm_family_config : Optional[dict]
        Arbitrary family config dict passed directly (e.g. a ``GPT-5.6``
        entry kept outside ``LLM_CONFIGS``).  Takes precedence over
        ``llm_family``.  ``LLM_CONFIGS`` in ``prompt_moo.config`` is only a
        fallback registry of known families, so unknown families never need
        to be registered in ``config.py``.
    dataset : Optional[Dataset]
        Dataset instance used by the prompt-construction helpers.  May be
        omitted when only ``build_llms()`` is needed; the prompt helpers
        raise ``ValueError`` if invoked without a dataset.
    """

    def __init__(
        self,
        llm_family: Optional[str] = None,
        dataset: Optional[Dataset] = None,
        llm_family_config: Optional[dict] = None,
    ) -> None:
        if llm_family_config is not None:
            # An arbitrary config dict passed directly: LLM_CONFIGS in
            # config.py is only a fallback registry of known families.
            _validate_family_config(llm_family_config)
            self._config: Optional[dict] = llm_family_config
        elif llm_family is not None:
            if llm_family not in LLM_CONFIGS:
                raise ValueError(
                    f"Unknown LLM family: {llm_family!r}. "
                    f"Options: {list(LLM_CONFIGS.keys())}. "
                    f"Pass llm_family_config=... to use an arbitrary config dict."
                )
            self._config = LLM_CONFIGS[llm_family]
        else:
            self._config = None
        self.llm_family = llm_family
        self.dataset = dataset

    # -- cost registration --------------------------------------------------

    def _register_model_costs(self) -> None:
        """Register per-model input/output costs with ``litellm``.

        Delegates to the module-level ``_register_model_cost`` helper so the
        same registration logic is shared with the individual ``create_*_llm``
        factories.
        """
        if self._config is None:
            raise ValueError(
                "AlgorithmBuilder: no LLM family bound. Pass ``llm_family=...`` "
                "or ``llm_family_config=...`` to the constructor to register "
                "model costs."
            )
        for role in _ROLES:
            _register_model_cost(self._config, role)

    # -- LLM construction ----------------------------------------------------

    def build_llms(
        self,
        *,
        task_temperature: Optional[float] = None,
        optimizer_temperature: Optional[float] = None,
        gradient_temperature: Optional[float] = None,
        loss_temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Register costs, then build and return all four role LLMs.

        Returns
        -------
        dict
            ``{"task_model": ..., "optimizer_model": ...,
               "gradient_model": ..., "loss_model": ...}``
        """
        if self._config is None:
            raise ValueError(
                "AlgorithmBuilder.build_llms: no LLM family bound. Pass "
                "``llm_family=...`` or ``llm_family_config=...`` to the "
                "constructor."
            )
        self._register_model_costs()

        temperatures = {
            "task_model":      task_temperature,
            "optimizer_model": optimizer_temperature,
            "gradient_model":  gradient_temperature,
            "loss_model":      loss_temperature,
        }

        llms: Dict[str, Any] = {}
        for role in _ROLES:
            llms[role] = create_role_llm(
                llm=self.llm_family,
                role=role,
                temperature=temperatures[role],
                family_config=self._config,
            )
        return llms

    # -- prompt construction --------------------------------------------------

    def _require_dataset(self) -> Dataset:
        """Return the bound dataset or raise if none was provided."""
        if self.dataset is None:
            raise ValueError(
                "AlgorithmBuilder: no dataset bound. Pass ``dataset=...`` to "
                "the constructor to use the prompt-construction helpers."
            )
        return self.dataset

    def build_prompt_skeleton(self, *, tasks: Optional[List[Task]] = None) -> str:
        """Build the frozen prompt skeleton from the bound dataset.

        See :func:`_build_prompt_skeleton` for the private implementation.

        Args:
            tasks: Optional task subset; defaults to ``dataset.tasks``.

        Returns:
            Prompt skeleton string (without ``## Output format`` section).
        """
        dataset = self._require_dataset()
        return _build_prompt_skeleton(
            dataset=dataset,
            tasks=tasks if tasks is not None else dataset.tasks,
        )

    def get_initial_prompt(self, *, tasks: Optional[List[Task]] = None) -> PromptTemplate:
        """Get the initial prompt for the bound dataset.

        See :func:`get_initial_prompt` for the module-level equivalent.

        Args:
            tasks: Optional task subset; defaults to ``dataset.tasks``.

        Returns:
            PromptTemplate configured for the selected tasks.
        """
        dataset = self._require_dataset()
        return _get_initial_prompt(
            dataset=dataset,
            tasks=tasks if tasks is not None else dataset.tasks,
        )

    def get_task_losses(self, *, tasks: Optional[List[Task]] = None) -> Dict[str, str]:
        """Get task losses from the bound dataset.

        See :func:`get_task_losses` for the module-level equivalent.

        Args:
            tasks: Optional task subset to filter losses for.

        Returns:
            Dict mapping task names to loss function names.
        """
        dataset = self._require_dataset()
        return _get_task_losses(dataset=dataset, tasks=tasks)

    def initialize_prompt_population(
        self,
        n: int,
        *,
        population: Optional[List[Dict[str, str]]] = None,
        tasks: Optional[List[Task]] = None,
    ) -> List[PromptTemplate]:
        """Build a seed population of ``n`` ``PromptTemplate`` instances.

        Used to seed the EvoPrompt algorithm's population.  When
        ``population`` is not provided, the dataset's hardcoded seed prompts
        are used (only for datasets that define them).

        See :func:`initialize_prompt_population` for the module-level
        equivalent and full semantics.

        Args:
            n: Number of seed prompts to return.
            population: Optional explicit seed population.  Each entry maps
                task name -> per-task instruction text.  When provided, the
                dataset's hardcoded seeds are ignored.
            tasks: Optional task subset; defaults to ``dataset.tasks``.

        Returns:
            List of ``n`` ``PromptTemplate`` instances.
        """
        dataset = self._require_dataset()
        return _initialize_prompt_population(
            n=n,
            dataset=dataset,
            population=population,
            tasks=tasks,
        )

    def get_single_task_prompt(self, *, task: Task) -> PromptTemplate:
        """Get the initial prompt for a single task on the bound dataset.

        See :func:`get_single_task_prompt` for the module-level equivalent.

        Args:
            task: The task to create a prompt for.

        Returns:
            PromptTemplate configured for this single task.
        """
        dataset = self._require_dataset()
        return _get_single_task_prompt(dataset=dataset, task=task)
