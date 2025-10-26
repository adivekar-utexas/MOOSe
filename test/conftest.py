"""
Pytest configuration and fixtures for PromptMOO tests.

This module provides shared fixtures for API keys and other test configuration.
"""

import os
from pathlib import Path
from typing import Optional

import pytest
from dotenv import load_dotenv


@pytest.fixture(scope="session")
def openrouter_api_key() -> Optional[str]:
    """Load OpenRouter API key from _env file.
    
    Returns:
        The API key if found, None otherwise.
    """
    # Load from _env file in the project root
    env_path = Path(__file__).parent.parent / "_env"
    load_dotenv(env_path)
    return os.getenv("OPENROUTER_API_KEY")


@pytest.fixture(scope="session")
def hf_token() -> Optional[str]:
    """Load HuggingFace token from _env file.
    
    Returns:
        The token if found, None otherwise.
    """
    # Load from _env file in the project root
    env_path = Path(__file__).parent.parent / "_env"
    load_dotenv(env_path)
    return os.getenv("HF_TOKEN")


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test (requires API keys)"
    )

