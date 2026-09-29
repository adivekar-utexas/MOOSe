"""
Global configuration for PromptMOO.

Provides a single source of truth for all tunable defaults (timeouts, temperatures,
max_tokens, rate limits, retry config, etc.).

Pattern follows SlowBurn/Concurry: a mutable singleton ``promptmoo_config``
whose ``defaults`` field can be mutated at runtime or scoped via ``temp_config()``.
"""

from contextlib import contextmanager
from typing import Any, Dict, Generator

from morphic import MutableTyped
from pydantic import ConfigDict, Field, confloat, conint


class PromptMOODefaults(MutableTyped):
    """All tunable defaults for PromptMOO, in one place.

    Call sites read from ``promptmoo_config.defaults.<field>`` at call time.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    # Batch-level timeout for .result() calls in pipeline components
    batch_invocation_timeout: confloat(gt=0.0) = 3600.0

    # Per-LLM-role timeouts (used in create_*_llm factory functions)
    task_llm_timeout: confloat(gt=0.0) = 60.0
    optimizer_llm_timeout: confloat(gt=0.0) = 600.0
    gradient_llm_timeout: confloat(gt=0.0) = 600.0
    loss_llm_timeout: confloat(gt=0.0) = 60.0

    # Per-LLM-role max_tokens
    task_llm_max_tokens: conint(ge=1) = 256
    optimizer_llm_max_tokens: conint(ge=1) = 16384
    gradient_llm_max_tokens: conint(ge=1) = 8192
    loss_llm_max_tokens: conint(ge=1) = 1024

    # Temperature defaults per role (fallback when the algorithm class does
    # not specify a preference, i.e. leaves its temperature field as None).
    # Values match the paper: task=0.1, optimizer/gradient/loss=0.7.
    task_llm_temperature: confloat(ge=0.0, le=2.0) = 0.1
    optimizer_llm_temperature: confloat(ge=0.0, le=2.0) = 0.7
    gradient_llm_temperature: confloat(ge=0.0, le=2.0) = 0.7
    loss_llm_temperature: confloat(ge=0.0, le=2.0) = 0.7

    # Per-LLM-role endpoint/cost limits. These are the fallback values used
    # by the LLM factories when a role's ``LLM_CONFIGS`` entry is missing or
    # leaves a field as ``None``. 
    task_llm_max_calls_5h: conint(ge=1) = 30000
    task_llm_max_calls_1w: conint(ge=1) = 78000
    task_llm_budget_5h_usd: confloat(gt=0.0) = 7.0
    task_llm_max_concurrent: conint(ge=1) = 10

    optimizer_llm_max_calls_5h: conint(ge=1) = 3000
    optimizer_llm_max_calls_1w: conint(ge=1) = 8000
    optimizer_llm_budget_5h_usd: confloat(gt=0.0) = 3.0
    optimizer_llm_max_concurrent: conint(ge=1) = 10

    gradient_llm_max_calls_5h: conint(ge=1) = 3000
    gradient_llm_max_calls_1w: conint(ge=1) = 8000
    gradient_llm_budget_5h_usd: confloat(gt=0.0) = 3.0
    gradient_llm_max_concurrent: conint(ge=1) = 10

    loss_llm_max_calls_5h: conint(ge=1) = 3000
    loss_llm_max_calls_1w: conint(ge=1) = 8000
    loss_llm_budget_5h_usd: confloat(gt=0.0) = 3.0
    loss_llm_max_concurrent: conint(ge=1) = 10

    # Shared rate limits (across all 4 LLM workers per experiment)
    max_parallel_calls: conint(ge=1) = 20
    max_rpm: conint(ge=1) = 1_000
    max_input_tpm: conint(ge=1) = 10_000_000
    max_output_tpm: conint(ge=1) = 1_000_000

    # Retry
    num_retries: conint(ge=0) = 10
    retry_algorithm: str = "Fibonacci"
    retry_wait: confloat(ge=0.0) = 2.0
    retry_jitter: confloat(ge=0.0) = 0.7

    # Training loop
    substep_delay: confloat(ge=0.0) = 1.5

    # Verbosity
    verbosity: conint(ge=0) = 1


class PromptMOOConfig(MutableTyped):
    """Top-level config object. The global singleton is ``promptmoo_config``."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    defaults: PromptMOODefaults = Field(default_factory=PromptMOODefaults)

    def reset_to_defaults(self) -> None:
        """Restore all defaults to their original values."""
        object.__setattr__(self, "defaults", PromptMOODefaults())


promptmoo_config = PromptMOOConfig()


@contextmanager
def temp_config(**overrides: Any) -> Generator[PromptMOOConfig, None, None]:
    """Temporarily override config defaults within a ``with`` block.

    All keyword arguments must be valid field names on ``PromptMOODefaults``.
    On exit (normal or exception), the original values are restored.

    Usage::

        from prompt_moo.config import temp_config

        with temp_config(batch_invocation_timeout=300, verbosity=0):
            results = algo.train(dataset, initial_prompt)

    Raises:
        ValueError: If any key is not a recognized PromptMOODefaults field.
    """
    defaults = promptmoo_config.defaults
    valid_fields = set(PromptMOODefaults.model_fields.keys())
    unknown = set(overrides.keys()) - valid_fields
    if len(unknown) > 0:
        raise ValueError(
            f"Unknown config key(s): {sorted(unknown)}. Valid: {sorted(valid_fields)}"
        )
    saved = {k: getattr(defaults, k) for k in overrides}
    try:
        for key, value in overrides.items():
            setattr(defaults, key, value)
        yield promptmoo_config
    finally:
        for key, value in saved.items():
            setattr(defaults, key, value)


# ---------------------------------------------------------------------------
# LLM provider configurations
# ---------------------------------------------------------------------------
# Static registry of LLM families.  Each key maps to a dict describing:
#   - reasoning: whether the model uses extended thinking
#   - api_base / load_balancing / endpoint_env_vars: pool construction
#   - task_model / optimizer_model / loss_model / gradient_model: per-role
#     dicts with ``name``, rate-limit caps, pricing, and concurrency.
#
# This is intentionally a plain dict (not a Pydantic model) because it is a
# static lookup table, not something overridden at runtime via ``temp_config``.

LLM_CONFIGS: Dict[str, dict] = {
    "DeepSeek": {
        "reasoning": False,
        "provider_order": {},

        # One shared API base for all DeepSeek OpenCode-Go endpoints
        "api_base": "https://openrouter.ai/api/v1",
        "load_balancing": "RoundRobin",
        "endpoint_env_vars": ["AG0", "AG1", "AG2", "AG3", "AG4", "AG5"],

        # Per-role model configs (task/optimizer/loss/gradient)
        "task_model": {
            "name": "openai/openrouter/deepseek/deepseek-v4-flash",
            "max_calls_5h": 30000,
            "max_calls_1w": 78000,
            "budget_5h_usd": 7.0,
            "max_concurrent": 10,
            "input_cost_per_token": 0.14 / 1_000_000,
            "output_cost_per_token": 0.28 / 1_000_000,
        },
        "optimizer_model": {
            "name": "openai/openrouter/deepseek/deepseek-v4-pro",
            "max_calls_5h": 3000,
            "max_calls_1w": 8000,
            "budget_5h_usd": 3.0,
            "max_concurrent": 10,
            "input_cost_per_token": 0.435 / 1_000_000,
            "output_cost_per_token": 0.87 / 1_000_000,
        },
        "loss_model": {
            "name": "openai/openrouter/deepseek/deepseek-v4-pro",
            "max_calls_5h": 3000,
            "max_calls_1w": 8000,
            "budget_5h_usd": 3.0,
            "max_concurrent": 10,
            "input_cost_per_token": 0.435 / 1_000_000,
            "output_cost_per_token": 0.87 / 1_000_000,
        },
        "gradient_model": {
            "name": "openai/openrouter/deepseek/deepseek-v4-pro",
            "max_calls_5h": 3000,
            "max_calls_1w": 8000,
            "budget_5h_usd": 3.0,
            "max_concurrent": 10,
            "input_cost_per_token": 0.435 / 1_000_000,
            "output_cost_per_token": 0.87 / 1_000_000,
        },
    },

    "Custom": {
        "task_model": "openai/openrouter/qwen/qwen3-8b",
        "optimizer_model": "openai/openrouter/qwen/qwen3-235b-a22b-2507",
        "loss_model": "openai/openrouter/qwen/qwen3-235b-a22b-2507",
        "gradient_model": "openai/opencode-go/deepseek-v4-pro",
        "reasoning": False,
        "provider_order": {},
    },

    "claude4.6": {
        "reasoning": False,
        "provider_order": {},

        # One shared API base for all claude endpoints
        "api_base": "https://openrouter.ai/api/v1",
        "load_balancing": "RoundRobin",
        "endpoint_env_vars": ["AG0", "AG1", "AG2"],

        # Per-role model configs
        "task_model": {
            "name": "openai/openrouter/anthropic/claude-sonnet-4.6",
            "max_calls_5h": 2000,
            "max_calls_1w": 5000,
            "budget_5h_usd": 8.0,
            "max_concurrent": 10,
            "input_cost_per_token": 3.0 / 1_000_000,
            "output_cost_per_token": 15.0 / 1_000_000,
        },
        "optimizer_model": {
            "name": "openai/openrouter/anthropic/claude-sonnet-4.6",
            "max_calls_5h": 2000,
            "max_calls_1w": 5000,
            "budget_5h_usd": 8.0,
            "max_concurrent": 10,
            "input_cost_per_token": 3.0 / 1_000_000,
            "output_cost_per_token": 15.0 / 1_000_000,
        },
        "loss_model": {
            "name": "openai/openrouter/anthropic/claude-sonnet-4.6",
            "max_calls_5h": 2000,
            "max_calls_1w": 5000,
            "budget_5h_usd": 8.0,
            "max_concurrent": 10,
            "input_cost_per_token": 3.0 / 1_000_000,
            "output_cost_per_token": 15.0 / 1_000_000,
        },
        "gradient_model": {
            "name": "openai/openrouter/anthropic/claude-sonnet-4.6",
            "max_calls_5h": 2000,
            "max_calls_1w": 5000,
            "budget_5h_usd": 8.0,
            "max_concurrent": 10,
            "input_cost_per_token": 3.0 / 1_000_000,
            "output_cost_per_token": 15.0 / 1_000_000,
        },
    },
}
