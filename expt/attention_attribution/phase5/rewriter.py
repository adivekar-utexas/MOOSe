"""Rewrite an instruction to a target token count while preserving meaning.

Protocol:
  1. Ask the LLM for a rewrite with explicit tokenizer-count guidance.
  2. Tokenize the candidate; accept if within ±tolerance of target.
  3. If out of tolerance, retry with corrective hint ("candidate was N; aim
     for target M"). Cap at `max_retries`.
  4. Validate meaning-preservation via keyword-overlap (Jaccard over content
     words). Hard-fail if below threshold — silent degradation of the
     instruction would sabotage the causal experiment.

The LLM client is abstracted so tests can inject a stub.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Protocol


# Trivial English stopword set — intentionally small so we measure content
# overlap, not scaffolding. Extend only if clearly needed.
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "do", "does",
    "for", "from", "has", "have", "if", "in", "is", "it", "its", "no", "not",
    "of", "on", "or", "so", "such", "that", "the", "then", "this", "to",
    "was", "were", "will", "with", "you", "your", "we", "our", "also",
    "which", "who", "what", "when", "where", "how", "why", "should",
    "should not", "shall", "can", "could", "would", "may", "might", "must",
    "any", "all", "each", "every", "some", "more", "most", "very",
})

_PREAMBLE_RE = re.compile(
    r"^\s*(?:here(?:'s|\s+is)\s+(?:the|a|your)\s+rewritten[^:\n]*[:\n]\s*"
    r"|rewritten\s+instruction[:\n]\s*"
    r"|rewrite[:\n]\s*)",
    re.IGNORECASE,
)


class LLMClient(Protocol):
    def __call__(self, *, prompt: str) -> str: ...


@dataclass(frozen=True)
class RewriteResult:
    text: str
    n_tokens: int
    retries_used: int
    keyword_overlap: float


def _strip_preamble(text: str) -> str:
    return _PREAMBLE_RE.sub("", text, count=1).strip()


def _content_words(text: str) -> List[str]:
    """Split on word boundaries, lowercase, drop stopwords and ≤2-char tokens."""
    tokens = re.findall(r"[A-Za-z][A-Za-z'-]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 2]


def keyword_overlap(original: str, candidate: str) -> float:
    """Jaccard overlap on content words — loose meaning-preservation check."""
    a = set(_content_words(original))
    b = set(_content_words(candidate))
    if not a:
        return 1.0
    intersection = a & b
    return len(intersection) / len(a)


def _count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _build_rewrite_prompt(
    original: str, target: int, current: int, last_attempt_note: str = ""
) -> str:
    note = f"\n\n{last_attempt_note}" if last_attempt_note else ""
    return (
        "You are editing an instruction text so it reaches a specific token "
        "length while keeping its meaning intact.\n"
        f"Target token count: {target} (±5 acceptable).\n"
        f"Current token count: {current}.\n\n"
        "Rules:\n"
        "- Preserve the original intent, domain-specific terminology, and "
        "every score-mapping directive (e.g. 'rate 1-5', 'on a scale of X').\n"
        "- Do NOT add new criteria, examples, or constraints that weren't "
        "in the original.\n"
        "- Do NOT include a preamble, explanation, or surrounding quotes in "
        "your answer. Output ONLY the rewritten instruction text, nothing "
        "else.\n\n"
        "Original instruction:\n"
        f"{original}"
        f"{note}"
    )


def rewrite_to_length(
    instruction: str,
    *,
    target_tokens: int,
    tokenizer,
    llm_client: LLMClient,
    tolerance: int = 5,
    max_retries: int = 3,
    min_keyword_overlap: float = 0.8,
) -> RewriteResult:
    """Produce a rewrite within `target_tokens ± tolerance` or raise."""
    last_note = ""
    last_candidate: Optional[str] = None
    last_count: Optional[int] = None
    for attempt in range(max_retries + 1):
        current = _count_tokens(tokenizer, instruction)
        prompt = _build_rewrite_prompt(instruction, target_tokens, current, last_note)
        raw = llm_client(prompt=prompt)
        candidate = _strip_preamble(raw).strip()
        n = _count_tokens(tokenizer, candidate)
        last_candidate, last_count = candidate, n
        if abs(n - target_tokens) <= tolerance:
            overlap = keyword_overlap(instruction, candidate)
            if overlap < min_keyword_overlap:
                raise RuntimeError(
                    f"Rewrite passed length check but content-word overlap "
                    f"was {overlap:.2f} < {min_keyword_overlap:.2f}. "
                    f"Rejecting to avoid silent meaning loss.\n"
                    f"Original: {instruction!r}\nCandidate: {candidate!r}"
                )
            return RewriteResult(
                text=candidate, n_tokens=n, retries_used=attempt,
                keyword_overlap=overlap,
            )
        # Out of tolerance — prepare corrective hint.
        direction = "shorter" if n > target_tokens else "longer"
        last_note = (
            f"Previous attempt was {n} tokens (target {target_tokens}). "
            f"Make it {direction}."
        )
    assert last_candidate is not None and last_count is not None
    raise RuntimeError(
        f"Could not converge to {target_tokens} ± {tolerance} tokens after "
        f"{max_retries + 1} attempts. Final candidate was {last_count} tokens."
    )


def build_litellm_client(
    *, model: str, providers: Optional[List[str]] = None,
    api_key: Optional[str] = None,
) -> Callable[..., str]:
    """Default LLM client via litellm — matches how Phase 1 calls OpenRouter."""
    import litellm

    def _client(*, prompt: str) -> str:
        kwargs = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 2048,
        }
        if api_key is not None:
            kwargs["api_key"] = api_key
        if providers:
            kwargs["extra_body"] = {"provider": {"order": providers}}
        resp = litellm.completion(**kwargs)
        return resp.choices[0].message.content or ""

    return _client
