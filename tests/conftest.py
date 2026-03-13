"""
Shared pytest configuration and fixtures for PromptMOO tests.

Provides:
- API key loading from _env file
- LLM worker factory fixtures (task_llm, shared_limits)
- File descriptor counting utilities
- Coroutine leak detection via sys.unraisablehook + gc.collect()
- Pytest configuration (timeout, markers, pythonpath)
"""
import gc
import os
import sys
import threading
import time
from typing import Optional

import pytest

# ---------------------------------------------------------------------------
# Pytest configuration
# ---------------------------------------------------------------------------
def pytest_configure(config):
    """Register custom markers and set default timeout."""
    config.addinivalue_line("markers", "integration: marks tests requiring real API calls (may cost money)")
    config.addinivalue_line("markers", "unit: marks pure unit tests (no network)")

    # Default timeout: 120s per test (generous for LLM API calls)
    timeout = config.getoption("--timeout", default=None)
    if timeout is None:
        config._inicache.setdefault("timeout", "120")
        config._inicache.setdefault("timeout_method", "thread")


# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def api_key():
    """Load OpenRouter API key from _env file. Skips if unavailable."""
    from dotenv import load_dotenv

    env_path = os.path.join(os.path.dirname(__file__), "..", "_env")
    load_dotenv(env_path)
    key = os.environ.get("OPENROUTER_API_KEY")
    if key is None or len(key) == 0:
        pytest.skip("OPENROUTER_API_KEY not set (needed for integration tests)")
    return key


# ---------------------------------------------------------------------------
# LLM worker factories
# ---------------------------------------------------------------------------
@pytest.fixture(scope="function")
def shared_limits():
    """Create shared LimitSet for LLM workers (fresh per test)."""
    from runner import create_shared_limits
    return create_shared_limits()


@pytest.fixture(scope="function")
def task_llm(api_key, shared_limits):
    """Create a task LLM worker using runner.py's exact config.

    Yields the worker and stops it after the test.
    """
    from runner import create_task_llm
    llm = create_task_llm(llm="llama3.1", api_key=api_key, limits=shared_limits)
    yield llm
    llm.stop()


# ---------------------------------------------------------------------------
# File descriptor counting
# ---------------------------------------------------------------------------
def count_open_fds() -> int:
    """Count open file descriptors for the current process.

    Returns -1 if counting is not supported on this platform.
    """
    pid = os.getpid()
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except FileNotFoundError:
        try:
            return len(os.listdir("/dev/fd"))
        except Exception:
            return -1


# ---------------------------------------------------------------------------
# Coroutine leak detection
# ---------------------------------------------------------------------------
# The standard warnings.filterwarnings("error") approach does NOT work for
# "coroutine was never awaited" because the warning fires during GC
# finalization. The resulting exception becomes an unraisable exception that
# Python logs as "Exception ignored" rather than propagating it.
#
# Instead we hook sys.unraisablehook (Python 3.8+) and force gc.collect()
# to flush leaked coroutines.

_coroutine_leak_events: list = []
_coroutine_leak_lock = threading.Lock()


def _coroutine_leak_hook(unraisable):
    """Intercept unraisable exceptions to detect leaked coroutines."""
    msg = str(unraisable.err_msg or "") + str(unraisable.object or "")
    if "coroutine" in msg and "was never awaited" in msg:
        with _coroutine_leak_lock:
            _coroutine_leak_events.append({
                "exc_type": unraisable.exc_type,
                "message": msg,
                "object": repr(unraisable.object),
            })
    # Still call the original hook so the message prints to stderr for visibility
    sys.__unraisablehook__(unraisable)


@pytest.fixture(autouse=True)
def detect_coroutine_leaks():
    """Autouse fixture: detects unawaited coroutine leaks after each test.

    Uses sys.unraisablehook + gc.collect() which is the only reliable
    method for catching these (warnings.filterwarnings("error") does NOT work
    because the warning fires during GC and becomes an unraisable exception).
    """
    original_hook = sys.unraisablehook
    sys.unraisablehook = _coroutine_leak_hook
    with _coroutine_leak_lock:
        _coroutine_leak_events.clear()

    yield

    # Force GC to finalize any leaked coroutines
    gc.collect()
    gc.collect()
    time.sleep(0.1)
    gc.collect()

    with _coroutine_leak_lock:
        leaks = list(_coroutine_leak_events)
        _coroutine_leak_events.clear()

    sys.unraisablehook = original_hook

    if len(leaks) > 0:
        details = "\n".join(f"  - {e['object']}: {e['message']}" for e in leaks)
        pytest.fail(
            f"{len(leaks)} coroutine(s) were never awaited:\n{details}",
            pytrace=False,
        )


# ---------------------------------------------------------------------------
# Cleanup between tests
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def cleanup_after_test():
    """Cleanup between tests: gc.collect to release resources."""
    yield
    gc.collect()
