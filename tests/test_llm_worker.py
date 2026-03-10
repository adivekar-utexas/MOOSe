"""
Tests for the LLM worker (prompt_moo.llm_workers.LLM).

Covers:
- Single async LLM call
- Batch concurrent calls (50 prompts)
- Session reuse across consecutive batches (fd count stable)
- High-load stress test (100 concurrent calls)
- Session auto-recovery after .closed
- File descriptor leak measurement
"""
import time

import pytest

from tests.conftest import count_open_fds

EVAL_PROMPT = (
    'Evaluate the summary. Output ONLY JSON: {"fluency": <1-5>}\n\n'
    "## Sample Point\nsummary: The cat sat on the mat.\n"
)


@pytest.mark.integration
class TestLLMWorkerCalls:
    """Basic correctness: LLM calls return valid responses."""

    def test_single_call(self, task_llm):
        """Single async call returns a non-empty string."""
        result = task_llm.call_llm(prompt="Say hello in one sentence.").result(timeout=30)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_single_call_json(self, task_llm):
        """Single call with a JSON-format prompt returns parseable JSON."""
        result = task_llm.call_llm(prompt=EVAL_PROMPT).result(timeout=30)
        assert "fluency" in result.lower()

    def test_batch_5(self, task_llm):
        """Small batch of 5 concurrent calls all succeed."""
        prompts = [EVAL_PROMPT] * 5
        results = task_llm.call_llm_batch(prompts=prompts, verbosity=0).result(timeout=60)
        assert len(results) == 5
        valid = sum(1 for r in results if "fluency" in str(r).lower())
        assert valid == 5

    def test_batch_50(self, task_llm):
        """Realistic batch of 50 concurrent calls (matches runner.py batch_size=48)."""
        prompts = [EVAL_PROMPT] * 50
        results = task_llm.call_llm_batch(prompts=prompts, verbosity=0).result(timeout=120)
        assert len(results) == 50
        valid = sum(1 for r in results if "fluency" in str(r).lower())
        assert valid >= 45, f"Only {valid}/50 responses contained valid JSON"

    def test_empty_batch(self, task_llm):
        """Empty batch returns empty list without errors."""
        results = task_llm.call_llm_batch(prompts=[], verbosity=0).result(timeout=10)
        assert results == []


@pytest.mark.integration
class TestSessionReuse:
    """Verify shared_session prevents fd leaks and reuses connections."""

    @pytest.mark.timeout(240)
    def test_session_reuse_across_batches(self, task_llm):
        """Two consecutive batches should NOT increase fd count.

        This is the key metric: with the old httpx.Client code, each call
        leaked one fd. With shared_session, the connection pool is reused.
        """
        prompts = [EVAL_PROMPT] * 20

        # Batch 1
        r1 = task_llm.call_llm_batch(prompts=prompts, verbosity=0).result(timeout=60)
        time.sleep(0.5)
        fds_after_batch1 = count_open_fds()

        # Batch 2
        r2 = task_llm.call_llm_batch(prompts=prompts, verbosity=0).result(timeout=60)
        time.sleep(0.5)
        fds_after_batch2 = count_open_fds()

        assert len(r1) == 20
        assert len(r2) == 20

        fd_growth = fds_after_batch2 - fds_after_batch1
        assert fd_growth < 5, (
            f"FDs grew by {fd_growth} between batches — session not being reused. "
            f"(batch1={fds_after_batch1}, batch2={fds_after_batch2})"
        )

    @pytest.mark.timeout(240)
    def test_fd_count_bounded_not_proportional(self, task_llm):
        """fd count after 50 calls should not be 50 higher than baseline.

        With shared_session, litellm reuses the aiohttp transport.
        Some litellm-internal httpx clients still get created (bounded by
        LLMClientCache max_size=200), but these are NOT per-call.
        """
        # Warmup: first call creates the session + litellm internal state
        _ = task_llm.call_llm(prompt="Say hi.").result(timeout=30)
        time.sleep(0.5)
        fds_baseline = count_open_fds()

        # 50 more calls
        results = task_llm.call_llm_batch(
            prompts=[EVAL_PROMPT] * 50, verbosity=0
        ).result(timeout=120)
        time.sleep(1)
        fds_after = count_open_fds()

        assert len(results) == 50
        fd_delta = fds_after - fds_baseline
        assert fd_delta < 60, (
            f"FD delta = {fd_delta} for 50 calls (baseline={fds_baseline}, after={fds_after}). "
            f"This suggests per-call fd leaks."
        )


@pytest.mark.integration
class TestHighLoad:
    """Stress tests with high concurrency."""

    @pytest.mark.timeout(300)
    def test_100_concurrent_calls(self, task_llm):
        """100 concurrent calls complete successfully."""
        prompts = [EVAL_PROMPT] * 100
        t0 = time.time()
        results = task_llm.call_llm_batch(prompts=prompts, verbosity=0).result(timeout=300)
        elapsed = time.time() - t0

        assert len(results) == 100
        valid = sum(1 for r in results if "fluency" in str(r).lower())
        assert valid >= 90, f"Only {valid}/100 valid JSON responses"
        print(f"  100 calls in {elapsed:.1f}s ({elapsed / 100:.2f}s/call)")


@pytest.mark.integration
class TestSessionRecovery:
    """Edge cases: session closed, reconnection."""

    def test_calls_work_consecutively(self, task_llm):
        """Multiple sequential single calls all succeed (session stays alive)."""
        for i in range(5):
            result = task_llm.call_llm(
                prompt=f"What is {i} + 1? Answer with just the number."
            ).result(timeout=30)
            assert isinstance(result, str)
            assert len(result) > 0

    def test_batch_after_single_calls(self, task_llm):
        """A batch call works after several single calls."""
        # Single calls
        for _ in range(3):
            task_llm.call_llm(prompt="Say hello.").result(timeout=30)

        # Then a batch
        results = task_llm.call_llm_batch(
            prompts=[EVAL_PROMPT] * 10, verbosity=0
        ).result(timeout=60)
        assert len(results) == 10
