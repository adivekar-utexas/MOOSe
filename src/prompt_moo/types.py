"""Shared types and utilities for PromptMOO."""

import re
from typing import Any, List, Optional, Protocol, runtime_checkable

from prompt_moo.exceptions import PromptParsingError


@runtime_checkable
class LLMPool(Protocol):
    """Duck-typed interface for LLM worker pools (e.g. SlowBurnLLM)."""

    def call_llm_batch(
        self,
        *,
        prompts: List[str],
        verbosity: int = 1,
        validator: Optional[Any] = None,
    ) -> Any:
        """Submit a batch of prompts and return a Future-like result."""
        ...

    def stop(self) -> None:
        """Shut down the pool."""
        ...


_SMART_QUOTES = '"\u201c\u201d\u201e\u201f\u00ab\u00bb'


def strip_smart_quotes(text: str) -> str:
    """Strip all leading/trailing straight and curly quotes from *text*.

    Replaces the repeated ``.removeprefix('\"').removesuffix('\"')`` chains
    that appeared throughout the optimizer parsers.
    """
    return text.strip(_SMART_QUOTES)


_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)
_ESCAPED_BRACE_OPEN_RE = re.compile(r"^(\s*)\{\{", re.MULTILINE)
_ESCAPED_BRACE_CLOSE_RE = re.compile(r"\}\}(\s*)$", re.MULTILINE)


def clean_json_response(response: str) -> str:
    """Extract and clean a JSON object from a raw LLM response string.

    Strips surrounding whitespace, replaces escaped ``{{`` / ``}}`` that
    appear at line boundaries (template artefacts) with single braces,
    then returns the outermost ``{...}`` block.

    Raises:
        PromptParsingError: If the response contains no JSON object.
    """
    text = response.strip()
    text = _ESCAPED_BRACE_OPEN_RE.sub(r"\1{", text)
    text = _ESCAPED_BRACE_CLOSE_RE.sub(r"}\1", text)

    match = _JSON_BLOCK_RE.search(text)
    if match is None:
        raise PromptParsingError(
            f"No JSON object found in LLM response: {response[:200]!r}"
        )
    return match.group(0)
