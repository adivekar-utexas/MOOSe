import os
from typing import Any, Dict, Optional

from slowburn import create_llm, CostLimit
from concurry import RateLimit, RateLimitAlgorithm

from prompt_moo.config import LLM_CONFIGS, promptmoo_config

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
    model_cfg = preset_cfg[role]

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


def create_role_llm(*, llm: str, role: str, reasoning: bool = False, temperature: Optional[float] = None) -> Any:
    """Build an LLM pool for a single role from the ``LLM_CONFIGS`` entry.

    Every tuning value (model name, ``max_tokens``, ``timeout``,
    ``temperature``, and the endpoint/cost limits) is resolved with this
    precedence:

    1. Explicit ``temperature`` argument (algorithm-level override).
    2. The role config in ``LLM_CONFIGS[llm][f"{role_short}_model"]``.
    3. ``promptmoo_config.defaults.<role_short>_llm_*``.

    If a per-role config field is missing or ``None``, the global
    ``promptmoo_config.defaults`` value is used (e.g. role configs that are a
    plain model-name string get every limit from defaults).

    Args:
        llm: Key into ``LLM_CONFIGS`` (e.g. ``"DeepSeek"``).
        role: One of ``"task_model"``, ``"optimizer_model"``,
            ``"gradient_model"``, ``"loss_model"``.
        reasoning: Unused; the family-level ``config.get("reasoning")`` flag
            is authoritative.
        temperature: Explicit temperature override (highest precedence).

    Returns:
        A slowburn LLM pool configured for the given role.

    Raises:
        ValueError: If ``llm`` or ``role`` is unknown.
    """
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")
    if role not in _ROLES:
        raise ValueError(f"Unknown role: {role!r}. Options: {list(_ROLES)}")

    config = LLM_CONFIGS[llm]
    role_short = role.replace("_model", "")
    _register_model_cost(config, role)

    # Resolve the model config. Prefer the family-level role config dict; if
    # it is a plain string or missing, fall back to the family-level ``role``
    # key, then error.
    role_cfg = config.get(f"{role_short}_model")
    if isinstance(role_cfg, str):
        model_name = role_cfg
    else:
        model_name = (role_cfg or config.get(role) or {}).get("name")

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
# LLMBuilder – unified entry-point for constructing all four role LLMs
# ---------------------------------------------------------------------------
class LLMBuilder:
    """Build and register all four role LLMs for a given LLM family.

    Usage::

        builder = LLMBuilder("DeepSeek")
        llms = builder.build_llms()
        # llms == {"task": ..., "optimizer": ..., "gradient": ..., "loss": ...}

    The builder also registers per-model costs with ``litellm`` so that
    cost-tracking callbacks see the correct pricing.

    Parameters
    ----------
    llm_family : str
        Key into ``LLM_CONFIGS`` (e.g. ``"DeepSeek"``, ``"claude4.6"``).
    """

    def __init__(self, llm_family: str) -> None:
        if llm_family not in LLM_CONFIGS:
            raise ValueError(
                f"Unknown LLM family: {llm_family!r}. "
                f"Options: {list(LLM_CONFIGS.keys())}"
            )
        self.llm_family = llm_family
        self._config: dict = LLM_CONFIGS[llm_family]

    # -- cost registration --------------------------------------------------

    def _register_model_costs(self) -> None:
        """Register per-model input/output costs with ``litellm``.

        Delegates to the module-level ``_register_model_cost`` helper so the
        same registration logic is shared with the individual ``create_*_llm``
        factories.
        """
        for role in _ROLES:
            _register_model_cost(self._config, role)

    # -- build ---------------------------------------------------------------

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
            ``{"task": ..., "optimizer": ..., "gradient": ..., "loss": ...}``
        """
        self._register_model_costs()

        temperatures = {
            "task_model":      task_temperature,
            "optimizer_model": optimizer_temperature,
            "gradient_model":  gradient_temperature,
            "loss_model":      loss_temperature,
        }

        llms: Dict[str, Any] = {}
        for role in _ROLES:
            # short = role.replace("_model", "")
            llms[role] = create_role_llm(
                llm=self.llm_family,
                role=role,
                temperature=temperatures[role],
            )
        return llms
