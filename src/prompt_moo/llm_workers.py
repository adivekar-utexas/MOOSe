"""
LLM Worker Pool implementation using Concurry for parallel execution.

This module provides LLM workers with proper rate limiting, retries, and parallel execution.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import litellm
from concurry import CallLimit, LimitSet, RateLimit, RetryAlgorithm, Worker
from morphic import Typed
from morphic.registry import _str_normalize
from tqdm import tqdm as ProgressBar


def estimate_tokens(text: str, *, chars_per_token: float = 3.0) -> int:
    """Rough estimate of token count."""
    return int(len(text) // chars_per_token)


class LLMWorker(Worker, Typed, ABC):
    """Base LLM worker with Concurry integration.

    This is a Concurry Worker that can be run in pools with rate limiting.
    """

    model_name: str
    api_key: str
    temperature: float

    @abstractmethod
    def call_llm(self, prompt: str) -> str:
        """Single LLM call - implemented by subclasses.

        Args:
            prompt: Text prompt to send to LLM

        Returns:
            Text response from LLM
        """
        pass


class OpenRouterLLMWorker(LLMWorker):
    """OpenRouter LLM implementation with rate limiting."""

    def call_llm(self, prompt: str) -> str:
        """Call OpenRouter LLM with rate limiting and retries.

        Args:
            prompt: Text prompt to send to LLM

        Returns:
            Text response from LLM

        Raises:
            Exception: If all retries fail
        """
        if not self.api_key:
            raise ValueError("API key not set")

        # Estimate token usage for rate limiting
        input_tokens = estimate_tokens(prompt)
        # Estimate max output tokens (adjust based on your needs)
        output_tokens = 5_000

        # Acquire rate limits
        with self.limits.acquire(
            requested={"input_tokens": input_tokens, "output_tokens": output_tokens}
        ) as acq:
            model = "openrouter/" + self.model_name
            litellm.api_key = self.api_key
            messages = [{"role": "user", "content": prompt}]
            try:
                response = litellm.completion(
                    model=model,
                    messages=messages,
                    api_key=litellm.api_key,
                    temperature=self.temperature,
                    max_tokens=output_tokens - 1,
                )

                # Update actual token usage
                actual_input = (
                    response.usage.prompt_tokens
                    if hasattr(response.usage, "prompt_tokens")
                    else input_tokens
                )
                actual_output = (
                    response.usage.completion_tokens
                    if hasattr(response.usage, "completion_tokens")
                    else len(response.choices[0].message.content) // 4
                )
                # print(f"Actual input tokens: {actual_input}, Actual output tokens: {actual_output}")

                acq.update(
                    usage={
                        "input_tokens": actual_input,
                        "output_tokens": actual_output,
                    }
                )

                return response.choices[0].message.content

            except Exception as e:
                acq.update(usage={"input_tokens": input_tokens, "output_tokens": 0})
                raise e


class LLMWorkerPool(Typed):
    """Manages a pool of LLM workers with specific configuration.

    This class creates and manages a Concurry worker pool with proper rate limiting.
    Each LLM pool can have its own prompts for different roles (task prediction, reflection, etc.).

    Attributes:
        name: Descriptive name like "task_llm", "optimizer_llm"
        worker_class: Registry key for worker type (e.g., "openrouter")
        model_name: Name of the LLM model
        api_key: API key for the LLM service
        max_workers: Maximum number of concurrent workers
        calls_per_minute: Rate limit for API calls
        input_tokens_per_minute: Rate limit for input tokens
        output_tokens_per_minute: Rate limit for output tokens
        temperature: Sampling temperature
        prompts: Dictionary of prompt templates for this LLM's role
    """

    name: str
    worker_class: str
    model_name: str
    api_key: str
    max_workers: int = 100
    worker_mode: str = "thread"
    calls_per_minute: int = 10_000
    input_tokens_per_minute: int = 10_000_000
    output_tokens_per_minute: int = 1_000_000
    temperature: float
    num_retries: int = 5
    retry_algorithm: RetryAlgorithm = RetryAlgorithm.Exponential
    retry_wait: float = 1.0
    retry_jitter: float = 0.3
    prompts: Dict[str, str] = {}
    retry_until: Optional[Callable]

    _pool: Optional[Any] = None  # Worker pool instance

    def post_initialize(self):
        """Initialize the worker pool with rate limiting."""
        if self._pool is not None:
            return self

        # Create LimitSet with rate limits
        limits = LimitSet(
            limits=[
                CallLimit(window_seconds=60, capacity=self.calls_per_minute),
                RateLimit(
                    key="input_tokens",
                    window_seconds=60,
                    capacity=self.input_tokens_per_minute,
                ),
                RateLimit(
                    key="output_tokens",
                    window_seconds=60,
                    capacity=self.output_tokens_per_minute,
                ),
            ],
            shared=True,
            mode=self.worker_mode,
        )

        # Create worker pool with Concurry
        # Uses thread pool with rate limiting and automatic retries
        if _str_normalize(self.worker_class) == "openrouter":
            worker_cls = OpenRouterLLMWorker
        else:
            raise ValueError(f"Unknown worker class: {self.worker_class}")
        self._pool = worker_cls.options(
            mode=self.worker_mode,
            max_workers=self.max_workers,
            limits=limits,
            num_retries=self.num_retries,  # 2 retries as specified in requirements
            retry_algorithm=self.retry_algorithm,
            retry_until=self.retry_until,
            retry_wait=self.retry_wait,
            retry_jitter=self.retry_jitter,
            retry_on=[
                Exception
            ],  # Retry on any exception (network errors, API errors, etc.)
        ).init(
            model_name=self.model_name,
            api_key=self.api_key,
            temperature=self.temperature,
        )

        return self

    def call_batch(self, prompts: List[str]) -> List[str]:
        """Call LLM on batch of prompts in parallel.

        Args:
            prompts: List of text prompts to send to LLM

        Returns:
            List of text responses from LLM (same order as input)
        """
        if len(prompts) == 0:
            return []

        futures = [
            self._pool.call_llm(p)
            for p in ProgressBar(prompts, desc="Submitting", disable=True)
        ]
        return [
            f.result() for f in ProgressBar(futures, desc="Collecting", disable=True)
        ]

    def get_prompt(self, key: str, **kwargs) -> str:
        """Get a prompt template and format it with kwargs.

        Args:
            key: Key for the prompt template
            **kwargs: Values to format into the template

        Returns:
            Formatted prompt string

        Raises:
            KeyError: If prompt key not found
        """
        if key not in self.prompts:
            raise KeyError(
                f"Prompt '{key}' not found in {self.name} prompts. Available: {list(self.prompts.keys())}"
            )
        return self.prompts[key].format(**kwargs)

    def stop(self):
        """Stop the worker pool and clean up resources."""
        if self._pool is not None:
            self._pool.stop()
