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


def build_balancing_pool_from_config(*, preset_cfg: dict, role: str, max_tokens: int, timeout: float, temperature: float):
    model_cfg = preset_cfg[role]
    model_name = model_cfg["name"]

    endpoints = [
        _endpoint_with_limits(
            endpoint_id=env_name,
            api_key=_require_env(env_name),
            max_calls_5h=model_cfg["max_calls_5h"],
            max_calls_1w=model_cfg["max_calls_1w"],
            budget_5h_usd=model_cfg["budget_5h_usd"],
            max_concurrent=model_cfg["max_concurrent"],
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


def create_task_llm(*, llm: str, reasoning: bool = False, temperature: Optional[float] = None) -> Any:
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")
    config = LLM_CONFIGS[llm]
    _register_model_cost(config, "task_model")

    cfg = promptmoo_config.defaults
    max_tokens = cfg.task_llm_max_tokens
    timeout = cfg.task_llm_timeout
    resolved_temperature = temperature if temperature is not None else cfg.task_llm_temperature

    model_name = config["task_model"]["name"]
    reasoning = config.get("reasoning", False)

    pool = build_balancing_pool_from_config(preset_cfg=config, role="task_model", max_tokens=max_tokens, timeout=timeout, temperature=resolved_temperature)
    _stamp_prompt_suffix(pool, model_name=model_name, reasoning=reasoning)
    return pool


def create_optimizer_llm(*, llm: str, temperature: Optional[float] = None) -> Any:
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")
    config = LLM_CONFIGS[llm]
    _register_model_cost(config, "optimizer_model")

    cfg = promptmoo_config.defaults
    max_tokens = cfg.optimizer_llm_max_tokens
    timeout = cfg.optimizer_llm_timeout
    resolved_temperature = temperature if temperature is not None else cfg.optimizer_llm_temperature

    model_name = config["optimizer_model"]["name"]
    reasoning = config.get("reasoning", False)

    pool = build_balancing_pool_from_config(preset_cfg=config, role="optimizer_model", max_tokens=max_tokens, timeout=timeout, temperature=resolved_temperature)
    _stamp_prompt_suffix(pool, model_name=model_name, reasoning=reasoning)
    return pool


def create_gradient_llm(*, llm: str, temperature: Optional[float] = None) -> Any:
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")
    config = LLM_CONFIGS[llm]
    _register_model_cost(config, "gradient_model")

    cfg = promptmoo_config.defaults
    max_tokens = cfg.gradient_llm_max_tokens
    timeout = cfg.gradient_llm_timeout
    resolved_temperature = temperature if temperature is not None else cfg.gradient_llm_temperature

    model_name = config["gradient_model"]["name"]
    reasoning = config.get("reasoning", False)

    pool = build_balancing_pool_from_config(preset_cfg=config, role="gradient_model", max_tokens=max_tokens, timeout=timeout, temperature=resolved_temperature)
    _stamp_prompt_suffix(pool, model_name=model_name, reasoning=reasoning)
    return pool


def create_loss_llm(*, llm: str, temperature: Optional[float] = None) -> Any:
    if llm not in LLM_CONFIGS:
        raise ValueError(f"Unknown LLM: {llm}. Options: {list(LLM_CONFIGS.keys())}")
    config = LLM_CONFIGS[llm]
    _register_model_cost(config, "loss_model")

    cfg = promptmoo_config.defaults
    max_tokens = cfg.loss_llm_max_tokens
    timeout = cfg.loss_llm_timeout
    resolved_temperature = temperature if temperature is not None else cfg.loss_llm_temperature

    model_name = config["loss_model"]["name"]
    reasoning = config.get("reasoning", False)

    pool = build_balancing_pool_from_config(preset_cfg=config, role="loss_model", max_tokens=max_tokens, timeout=timeout, temperature=resolved_temperature)
    _stamp_prompt_suffix(pool, model_name=model_name, reasoning=reasoning)
    return pool


# ---------------------------------------------------------------------------
# LLMBuilder – unified entry-point for constructing all four role LLMs
# ---------------------------------------------------------------------------

_ROLES = ("task_model", "optimizer_model", "gradient_model", "loss_model")

_CREATE_FN = {
    "task_model":      create_task_llm,
    "optimizer_model": create_optimizer_llm,
    "gradient_model":  create_gradient_llm,
    "loss_model":      create_loss_llm,
}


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
            short = role.replace("_model", "")
            create_fn = _CREATE_FN[role]
            llms[short] = create_fn(
                llm=self.llm_family,
                temperature=temperatures[role],
            )
        return llms
