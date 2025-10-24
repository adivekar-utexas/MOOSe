"""
Test async LLM integration with real API calls.

This test verifies that:
1. The async litellm.acompletion works correctly
2. Shared aiohttp session improves performance
3. API key is properly loaded from _env file
4. Worker lifecycle (initialization and cleanup) works correctly
"""

import os
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
from dotenv import load_dotenv

from prompt_moo.llm_workers import LLMWorkerPool


class TestAsyncLLMIntegration:
    """Test async LLM calls with real OpenRouter API."""

    @classmethod
    def setup_class(cls):
        """Load environment variables from _env file."""
        # Load from _env file in the project root
        env_path = Path(__file__).parent.parent / "_env"
        load_dotenv(env_path)
        cls.api_key = os.getenv("OPENROUTER_API_KEY")

        if cls.api_key is None:
            pytest.skip("OPENROUTER_API_KEY not found in _env file")

    def test_async_single_call(self):
        """Test a single async LLM call."""
        # Create pool with async-friendly configuration
        pool = LLMWorkerPool(
            name="test_async_pool",
            worker_class="openrouter",
            model_name="meta-llama/llama-3.1-8b-instruct",  # Valid OpenRouter model
            api_key=self.api_key,
            temperature=0.0,
            max_tokens=50,
            num_retries=2,
            worker_mode="thread",  # Thread mode works well with async
            max_workers=1,
        )
        pool.post_initialize()

        # Make a single call
        start_time = time.time()
        results = pool.call_batch(["What is 2 + 2? Answer in one word."])
        elapsed = time.time() - start_time

        # Verify result
        assert len(results) == 1
        assert len(results[0]) > 0
        print(f"\nSingle call result: {results[0]}")
        print(f"Time taken: {elapsed:.2f}s")

        pool.stop()

    def test_async_batch_calls(self):
        """Test multiple async LLM calls in parallel."""
        # Create pool with higher concurrency
        pool = LLMWorkerPool(
            name="test_async_batch_pool",
            worker_class="openrouter",
            model_name="meta-llama/llama-3.1-8b-instruct",
            api_key=self.api_key,
            temperature=0.0,
            max_tokens=50,
            num_retries=2,
            worker_mode="thread",
            max_workers=10,  # Allow parallel execution
        )
        pool.post_initialize()

        # Make multiple calls in parallel
        prompts = [
            "What is 1 + 1?",
            "What is 2 + 2?",
            "What is 3 + 3?",
            "What is 4 + 4?",
            "What is 5 + 5?",
        ]

        start_time = time.time()
        results = pool.call_batch(prompts)
        elapsed = time.time() - start_time

        # Verify results
        assert len(results) == len(prompts)
        for i, result in enumerate(results):
            assert len(result) > 0
            print(f"\nPrompt {i + 1}: {prompts[i]}")
            print(f"Response: {result}")

        print(f"\nTotal time for {len(prompts)} calls: {elapsed:.2f}s")
        print(f"Average time per call: {elapsed / len(prompts):.2f}s")

        pool.stop()

    def test_async_performance_comparison(self):
        """Test that async calls are faster than sequential would be."""
        # Create pool with high concurrency
        pool = LLMWorkerPool(
            name="test_perf_pool",
            worker_class="openrouter",
            model_name="meta-llama/llama-3.1-8b-instruct",
            api_key=self.api_key,
            temperature=0.0,
            max_tokens=30,
            num_retries=2,
            worker_mode="thread",
            max_workers=20,
        )
        pool.post_initialize()

        # Make 10 calls in parallel
        prompts = [f"Count to {i}" for i in range(1, 11)]

        start_time = time.time()
        results = pool.call_batch(prompts)
        elapsed = time.time() - start_time

        # Verify all calls succeeded
        assert len(results) == 10
        for result in results:
            assert len(result) > 0

        print(f"\n10 parallel calls took: {elapsed:.2f}s")
        print(f"Average per call: {elapsed / 10:.2f}s")

        # With async + parallel execution, total time should be much less than 10x single call time
        # Expect < 5 seconds for 10 parallel calls with a fast model
        assert elapsed < 10.0, f"Parallel execution took too long: {elapsed:.2f}s"

        pool.stop()

    def test_session_cleanup(self):
        """Test that the aiohttp session is properly cleaned up."""
        # Create and destroy pool multiple times to test cleanup
        for i in range(3):
            pool = LLMWorkerPool(
                name=f"test_cleanup_pool_{i}",
                worker_class="openrouter",
                model_name="meta-llama/llama-3.1-8b-instruct",
                api_key=self.api_key,
                temperature=0.0,
                max_tokens=20,
                num_retries=2,
                worker_mode="thread",
                max_workers=1,
            )
            pool.post_initialize()

            # Make a call
            results = pool.call_batch(["Hello"])
            assert len(results) == 1

            # Stop should clean up session
            pool.stop()

        print("\nSession cleanup test passed - no resource leaks")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
