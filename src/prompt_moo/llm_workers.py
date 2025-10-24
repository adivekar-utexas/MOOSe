"""
LLM Worker Pool implementation using Concurry for parallel execution.

This module provides LLM workers with proper rate limiting, retries, and parallel execution.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional

import aiohttp
import litellm
from aiohttp import ClientTimeout
from concurry import (
    CallLimit,
    LimitSet,
    ProgressBar,
    RateLimit,
    RetryAlgorithm,
    Worker,
    gather,
)
from morphic import Typed
from morphic.registry import _str_normalize

# from tqdm import tqdm as ProgressBar

# Suppress litellm's verbose info messages (empty lines and help URLs)
litellm.suppress_debug_info = True


def estimate_tokens(text: str, *, chars_per_token: float = 3.0) -> int:
    """Rough estimate of token count."""
    return int(len(text) // chars_per_token)


class LLMWorker(Worker, Typed, ABC):
    """Base LLM worker with Concurry integration.

    This is a Concurry Worker that can be run in pools with rate limiting.
    Uses async methods for better performance with litellm.
    """

    model_name: str
    api_key: str
    temperature: float
    client_timeout: int = 60
    _session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create the shared aiohttp session lazily.

        The session is created on first use rather than in post_initialize
        because aiohttp requires a running event loop, which may not exist
        during worker initialization.
        """
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=ClientTimeout(total=self.client_timeout)
            )
        return self._session

    def pre_stop(self):
        """Clean up the shared session before stopping."""
        if self._session is not None and not self._session.closed:
            # Close the session synchronously
            loop = None
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If event loop is running, schedule the close
                    asyncio.create_task(self._session.close())
                else:
                    # If not running, close it directly
                    loop.run_until_complete(self._session.close())
            except RuntimeError:
                # No event loop, create a new one
                loop = asyncio.new_event_loop()
                loop.run_until_complete(self._session.close())
                loop.close()
            self._session = None

    @abstractmethod
    async def call_llm(self, prompt: str, max_tokens: int) -> str:
        """Single LLM call - implemented by subclasses.

        Args:
            prompt: Text prompt to send to LLM
            max_tokens: Maximum tokens to generate

        Returns:
            Text response from LLM
        """
        pass


class OpenRouterLLMWorker(LLMWorker):
    """OpenRouter LLM implementation with async rate limiting for better performance."""

    async def call_llm(self, prompt: str, max_tokens: int) -> str:
        """Call OpenRouter LLM asynchronously with rate limiting and retries.

        Uses litellm.acompletion with a shared aiohttp session for significantly
        better performance on concurrent calls.

        Args:
            prompt: Text prompt to send to LLM
            max_tokens: Maximum tokens to generate

        Returns:
            Text response from LLM

        Raises:
            Exception: If all retries fail
        """
        if not self.api_key:
            raise ValueError("API key not set")

        # Get or create shared session (lazy initialization)
        session = await self._get_session()

        # Estimate token usage for rate limiting
        # Add 2.5x safety margin to account for message structure overhead and tokenizer variations
        estimated_tokens = estimate_tokens(prompt)
        input_tokens = int(estimated_tokens * 2.5) + 10  # Add extra buffer

        # Acquire rate limits
        with self.limits.acquire(
            requested={"input_tokens": input_tokens, "output_tokens": max_tokens}
        ) as acq:
            model = "openrouter/" + self.model_name
            litellm.suppress_debug_info = True
            litellm.api_key = self.api_key
            messages = [{"role": "user", "content": prompt}]
            try:
                # Use async completion with shared session for better performance
                # According to litellm docs, use client parameter for shared session
                response = await litellm.acompletion(
                    model=model,
                    messages=messages,
                    api_key=litellm.api_key,
                    temperature=self.temperature,
                    max_tokens=max_tokens - 1,
                    client=session,  # Shared aiohttp session for connection reuse
                )

                # Update actual token usage
                actual_input = getattr(response.usage, "prompt_tokens", input_tokens)
                actual_output = getattr(
                    response.usage,
                    "completion_tokens",
                    estimate_tokens(response.choices[0].message.content),
                )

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
    calls_per_minute: int = 1_000
    input_tokens_per_minute: int = 10_000_000
    output_tokens_per_minute: int = 1_000_000
    temperature: float
    max_tokens: int
    num_retries: int
    retry_algorithm: RetryAlgorithm = RetryAlgorithm.Exponential
    retry_wait: float = 1.0
    retry_jitter: float = 0.3
    prompts: Dict[str, str] = {}
    retry_until: Optional[Callable] = None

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

    def call_batch(self, prompts: List[str], verbosity: int = 1) -> List[str]:
        """Call LLM on batch of prompts in parallel.

        Args:
            prompts: List of text prompts to send to LLM
            verbosity: 0=silent, 1=default, 2=detailed, 3=debug (with LLM I/O)

        Returns:
            List of text responses from LLM (same order as input)
        """
        if len(prompts) == 0:
            return []

        # Log inputs if verbosity is 3
        if verbosity >= 3:
            print(f"\n[{self.name}] Sending {len(prompts)} prompts to LLM:")
            for i, prompt in enumerate(prompts):
                print(
                    f"  Prompt {i + 1}:\n{prompt[:500]}{'...' if len(prompt) > 500 else ''}\n"
                )

        futures = [
            self._pool.call_llm(p, max_tokens=self.max_tokens)
            for p in ProgressBar(prompts, desc="Submitting", disable=verbosity < 3)
        ]
        ## 2 min timeout for each LLM call
        results: List[str] = gather(futures, progress=verbosity >= 2)

        # Log outputs if verbosity is 3
        if verbosity >= 3:
            print(f"\n[{self.name}] Received {len(results)} responses from LLM:")
            for i, response in enumerate(results):
                print(
                    f"  Response {i + 1}:\n{response[:500]}{'...' if len(response) > 500 else ''}\n"
                )

        return results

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
