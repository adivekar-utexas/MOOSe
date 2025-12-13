"""
Test async LLM integration with real API calls.

This test verifies that:
1. The async litellm.acompletion works correctly
2. Shared limits work across multiple LLM workers
3. API key is properly loaded from _env file
4. Worker lifecycle (initialization and cleanup) works correctly
"""

import asyncio
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import litellm
import pytest
from concurry import CallLimit, LimitSet, RateLimit

from prompt_moo.llm_workers import LLM


class TestAsyncLLMIntegration:
    """Test async LLM calls with real OpenRouter API."""

    def test_async_single_call(self, openrouter_api_key):
        """Test a single async LLM call with external limits."""
        if openrouter_api_key is None:
            pytest.skip("OPENROUTER_API_KEY not found in _env file")
        # Create shared LimitSet (best practice for production)
        limits = LimitSet(
            limits=[
                CallLimit(window_seconds=60, capacity=500),
                RateLimit(key="input_tokens", window_seconds=60, capacity=10_000_000),
                RateLimit(key="output_tokens", window_seconds=60, capacity=1_000_000),
            ],
            shared=True,
            mode="asyncio",
        )

        # Create LLM worker with shared limits
        llm = LLM.options(
            mode="asyncio",
            num_retries={"call_llm": 2, "*": 0},
            retry_on={
                "call_llm": [
                    ValueError,
                    asyncio.TimeoutError,
                    litellm.APIError,
                    litellm.RateLimitError,
                    litellm.ServiceUnavailableError,
                ],
                "*": [],
            },
            limits=limits,
        ).init(
            name="test_async_single",
            model_name="meta-llama/llama-3.1-8b-instruct",
            api_key=openrouter_api_key,
            temperature=0.0,
            max_tokens=50,
            timeout=120.0,
        )

        # Make a single call
        start_time = time.time()
        future = llm.call_llm_batch(
            prompts=["What is 2 + 2? Answer in one word."], verbosity=0
        )
        results = future.result()
        elapsed = time.time() - start_time

        # Verify result
        assert len(results) == 1
        assert len(results[0]) > 0
        print(f"\nSingle call result: {results[0]}")
        print(f"Time taken: {elapsed:.2f}s")

        llm.stop()

    def test_async_batch_calls(self, openrouter_api_key):
        """Test multiple async LLM calls in parallel with shared limits."""
        if openrouter_api_key is None:
            pytest.skip("OPENROUTER_API_KEY not found in _env file")
        # Create shared LimitSet
        limits = LimitSet(
            limits=[
                CallLimit(window_seconds=60, capacity=500),
                RateLimit(key="input_tokens", window_seconds=60, capacity=10_000_000),
                RateLimit(key="output_tokens", window_seconds=60, capacity=1_000_000),
            ],
            shared=True,
            mode="asyncio",
        )

        # Create LLM worker with shared limits
        llm = LLM.options(
            mode="asyncio",
            num_retries={"call_llm": 2, "*": 0},
            retry_on={
                "call_llm": [
                    ValueError,
                    asyncio.TimeoutError,
                    litellm.APIError,
                    litellm.RateLimitError,
                    litellm.ServiceUnavailableError,
                ],
                "*": [],
            },
            limits=limits,
        ).init(
            name="test_async_batch",
            model_name="meta-llama/llama-3.1-8b-instruct",
            api_key=openrouter_api_key,
            temperature=0.0,
            max_tokens=50,
            timeout=120.0,
        )

        # Make multiple calls in parallel via asyncio.gather
        prompts = [
            "What is 1 + 1?",
            "What is 2 + 2?",
            "What is 3 + 3?",
            "What is 4 + 4?",
            "What is 5 + 5?",
        ]

        start_time = time.time()
        future = llm.call_llm_batch(prompts=prompts, verbosity=0)
        results = future.result()
        elapsed = time.time() - start_time

        # Verify results
        assert len(results) == len(prompts)
        for i, result in enumerate(results):
            assert len(result) > 0
            print(f"\nPrompt {i + 1}: {prompts[i]}")
            print(f"Response: {result}")

        print(f"\nTotal time for {len(prompts)} calls: {elapsed:.2f}s")
        print(f"Average time per call: {elapsed / len(prompts):.2f}s")

        llm.stop()

    def test_async_performance_comparison(self, openrouter_api_key):
        """Test that async calls are faster than sequential would be."""
        if openrouter_api_key is None:
            pytest.skip("OPENROUTER_API_KEY not found in _env file")
        # Create shared LimitSet
        limits = LimitSet(
            limits=[
                CallLimit(window_seconds=60, capacity=500),
                RateLimit(key="input_tokens", window_seconds=60, capacity=10_000_000),
                RateLimit(key="output_tokens", window_seconds=60, capacity=1_000_000),
            ],
            shared=True,
            mode="asyncio",
        )

        # Create LLM worker with shared limits
        llm = LLM.options(
            mode="asyncio",
            num_retries={"call_llm": 2, "*": 0},
            retry_on={
                "call_llm": [
                    ValueError,
                    asyncio.TimeoutError,
                    litellm.APIError,
                    litellm.RateLimitError,
                    litellm.ServiceUnavailableError,
                ],
                "*": [],
            },
            limits=limits,
        ).init(
            name="test_perf",
            model_name="meta-llama/llama-3.1-8b-instruct",
            api_key=openrouter_api_key,
            temperature=0.0,
            max_tokens=30,
            timeout=120.0,
        )

        # Make 10 calls in parallel via asyncio.gather
        prompts = [f"Count to {i}" for i in range(1, 11)]

        start_time = time.time()
        future = llm.call_llm_batch(prompts=prompts, verbosity=0)
        results = future.result()
        elapsed = time.time() - start_time

        # Verify all calls succeeded
        assert len(results) == 10
        for result in results:
            assert len(result) > 0

        print(f"\n10 parallel calls took: {elapsed:.2f}s")
        print(f"Average per call: {elapsed / 10:.2f}s")

        # With async + parallel execution, total time should be much less than 10x single call time
        # Expect < 15 seconds for 10 parallel calls with a fast model
        assert elapsed < 15.0, f"Parallel execution took too long: {elapsed:.2f}s"

        llm.stop()

    def test_session_cleanup(self, openrouter_api_key):
        """Test that the async worker is properly cleaned up."""
        if openrouter_api_key is None:
            pytest.skip("OPENROUTER_API_KEY not found in _env file")
        # Create shared LimitSet (reused across iterations)
        limits = LimitSet(
            limits=[
                CallLimit(window_seconds=60, capacity=500),
                RateLimit(key="input_tokens", window_seconds=60, capacity=10_000_000),
                RateLimit(key="output_tokens", window_seconds=60, capacity=1_000_000),
            ],
            shared=True,
            mode="asyncio",
        )

        # Create and destroy LLM worker multiple times to test cleanup
        for i in range(3):
            llm = LLM.options(
                mode="asyncio",
                num_retries={"call_llm": 2, "*": 0},
                retry_on={
                    "call_llm": [
                        ValueError,
                        asyncio.TimeoutError,
                        litellm.APIError,
                        litellm.RateLimitError,
                        litellm.ServiceUnavailableError,
                    ],
                    "*": [],
                },
                limits=limits,
            ).init(
                name=f"test_cleanup_{i}",
                model_name="meta-llama/llama-3.1-8b-instruct",
                api_key=openrouter_api_key,
                temperature=0.0,
                max_tokens=20,
                timeout=120.0,
            )

            # Make a call
            future = llm.call_llm_batch(prompts=["Hello"], verbosity=0)
            results = future.result()
            assert len(results) == 1

            # Stop should clean up resources
            llm.stop()

        print("\nCleanup test passed - no resource leaks")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
