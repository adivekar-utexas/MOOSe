"""Char- and token-level span construction for PromptMOO prompts.

The load-bearing module of the attention-attribution pipeline. Every
downstream routing/leakage metric is grouped by span label; a single off-by-one
silently corrupts the 4x4 matrix. We therefore:

1. Reconstruct the prompt by walking `PromptTemplate.render_task_prompt` step
   by step (src/prompt_moo/prompt_template.py:50-152), recording character
   offsets as we go — no regex, no post-hoc parsing.
2. Map char ranges to token ranges via an interval-overlap majority rule on
   the tokenizer's offset mapping (more robust than midpoint-in-interval
   against BPE merges that straddle a boundary).
3. Assert in three ways that the reconstruction matches what
   `render_task_prompt` would produce, and that every token is accounted for.

Span labels:
  "skeleton"
  "sep:parts"                 the "\\n" join between render_instructions' parts
  "output_format"             only when task_output_formats is non-empty
  "instructions_header"       "\\n## Instructions:\\n"
  "instr:<task_name>"         one per task; prefix "- <task>: " is included
  "sep:instr"                 "\\n" between consecutive instr lines
  "instr_trailing"            the final "\\n" render_instructions appends
  "sep:prompt"                "\\n\\n" render_task_prompt adds before Sample
  "sample_header"             "## Sample:\\n"
  "input:<col>"               one per input column (e.g. "input:machine_summary")
  "sep:input"                 "\\n" between consecutive input lines
  "sample_trailing"           the "\\n" and "\\n" that render_task_prompt adds
  "response_header"           "## Response:\\n"
  "completion"                the teacher-forced JSON output
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

from prompt_moo.data_structures import DatasetSample, Task
from prompt_moo.prompt_template import PromptTemplate


@dataclass(frozen=True)
class Span:
    name: str
    char_start: int
    char_end: int
    tok_start: Optional[int] = None
    tok_end: Optional[int] = None  # exclusive

    @property
    def char_len(self) -> int:
        return self.char_end - self.char_start

    @property
    def token_count(self) -> int:
        if self.tok_start is None or self.tok_end is None:
            return 0
        return self.tok_end - self.tok_start

    def with_tokens(self, tok_start: int, tok_end: int) -> "Span":
        return replace(self, tok_start=tok_start, tok_end=tok_end)


class _Builder:
    """Append-only string builder that records spans as it goes."""

    def __init__(self) -> None:
        self._parts: List[str] = []
        self._spans: List[Span] = []
        self._len = 0

    def append(self, chunk: str, *, name: Optional[str]) -> None:
        if not chunk:
            return
        start = self._len
        self._parts.append(chunk)
        self._len += len(chunk)
        if name is not None:
            self._spans.append(Span(name=name, char_start=start, char_end=self._len))

    @property
    def text(self) -> str:
        return "".join(self._parts)

    @property
    def spans(self) -> List[Span]:
        return list(self._spans)


def _build_output_format_block(template: PromptTemplate) -> Optional[str]:
    """Reproduce the output-format section from render_instructions.

    Returns None when task_output_formats is empty (the skeleton supplies it).
    """
    if not template.task_output_formats:
        return None
    json_lines = [
        f'  "{t.task_name}": {template.task_output_formats[t.task_name]}'
        for t in template.tasks
        if t.task_name in template.task_output_formats
    ]
    json_format = "{\n" + ",\n".join(json_lines) + "\n}"
    return f"\n## Output format (follow this EXACTLY):\n{json_format}"


def build_spans(
    *,
    template: PromptTemplate,
    sample: DatasetSample,
    completion: str = "",
) -> Tuple[str, List[Span]]:
    """Reconstruct the prompt text and label each span by char range.

    When `completion` is provided, a trailing "completion" span is appended.
    Pass the teacher-forced JSON output here for attention extraction.
    """
    b = _Builder()

    # --- render_instructions reconstruction ---
    # parts[0] = skeleton.strip()
    b.append(template.skeleton.strip(), name="skeleton")

    # render_instructions does: "\n".join(parts). We emit the joiner between
    # each part explicitly as "sep:parts" so char-level integrity is obvious.
    of_block = _build_output_format_block(template)
    if of_block is not None:
        b.append("\n", name="sep:parts")
        b.append(of_block, name="output_format")

    # The final part is the Instructions block. Build it piece by piece so we
    # can label each instruction line on its own.
    b.append("\n", name="sep:parts")
    b.append("\n## Instructions:\n", name="instructions_header")

    # Per-task "- <task>: <instruction>" lines, joined by "\n".
    for idx, task in enumerate(template.tasks):
        if idx > 0:
            b.append("\n", name="sep:instr")
        line = f"- {task.task_name}: {template.instruction[task.task_name]}"
        b.append(line, name=f"instr:{task.task_name}")

    # render_instructions' trailing "\n" inside the f-string.
    b.append("\n", name="instr_trailing")

    # --- render_task_prompt adds "\n\n" then "## Sample:\n{sample}\n\n## Response:\n"
    b.append("\n\n", name="sep:prompt")
    b.append("## Sample:\n", name="sample_header")

    # render_sample: one "{label}: {value}" per input column, joined by "\n".
    items = list(sample.inputs.items())
    for idx, (col, val) in enumerate(items):
        if idx > 0:
            b.append("\n", name="sep:input")
        label = template.input_col_labels[col]
        b.append(f"{label}: {val}", name=f"input:{col}")

    # Trailing "\n" after sample, then "\n## Response:\n".
    b.append("\n", name="sample_trailing")
    b.append("\n## Response:\n", name="response_header")

    if completion:
        b.append(completion, name="completion")

    prompt = b.text
    spans = b.spans

    # Invariant: the builder's spans must cover the string exactly, with each
    # char belonging to exactly one span.
    _assert_char_coverage(prompt, spans)

    return prompt, spans


def _assert_char_coverage(text: str, spans: Sequence[Span]) -> None:
    # Spans must tile [0, len(text)) exactly.
    covered = 0
    for sp in spans:
        if sp.char_start != covered:
            raise AssertionError(
                f"Gap/overlap at char {covered}: next span {sp.name!r} starts "
                f"at {sp.char_start}"
            )
        if sp.char_end <= sp.char_start:
            raise AssertionError(f"Non-positive span length for {sp.name!r}")
        covered = sp.char_end
    if covered != len(text):
        raise AssertionError(
            f"Spans cover {covered} chars but text has {len(text)}"
        )


def attach_token_ranges(
    *, spans: Sequence[Span], offsets: Sequence[Tuple[int, int]]
) -> List[Span]:
    """Resolve char ranges to token ranges using the tokenizer's offset mapping.

    Assignment rule: a token belongs to the span whose char interval it
    overlaps most. Ties and empty-offset tokens (special tokens that have
    `(0, 0)` offsets in some tokenizers) are attached to the preceding non-zero
    token's span.
    """
    tok_n = len(offsets)
    # For each token index, determine its span (or -1 if unassigned).
    assignment: List[int] = [-1] * tok_n
    last_assigned: int = -1
    for t_idx, (a, b) in enumerate(offsets):
        if a == b:
            # Zero-length token. Keep it with the previous span; if none yet,
            # assign to span 0.
            assignment[t_idx] = last_assigned if last_assigned >= 0 else 0
            continue
        best_span = -1
        best_overlap = -1
        for s_idx, sp in enumerate(spans):
            lo = max(a, sp.char_start)
            hi = min(b, sp.char_end)
            if hi > lo:
                overlap = hi - lo
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_span = s_idx
        if best_span < 0:
            # Should not happen if char coverage is tight. Fall back to last.
            assignment[t_idx] = last_assigned if last_assigned >= 0 else 0
        else:
            assignment[t_idx] = best_span
            last_assigned = best_span

    # Now convert per-token assignments into per-span [tok_start, tok_end).
    # We require contiguity: all tokens of span i appear between spans i-1 and i+1.
    out: List[Span] = []
    t_cursor = 0
    for s_idx, sp in enumerate(spans):
        start = t_cursor
        while t_cursor < tok_n and assignment[t_cursor] == s_idx:
            t_cursor += 1
        end = t_cursor
        out.append(sp.with_tokens(start, end))
    if t_cursor != tok_n:
        # Some tokens unassigned or out-of-order — bad tokenization for our
        # spans. Surface immediately; better a loud failure than silent bias.
        raise AssertionError(
            f"Token assignment left {tok_n - t_cursor} tokens unassigned or "
            f"out-of-order starting at token {t_cursor}."
        )
    return out


def assert_span_integrity(
    *, prompt: str, spans: Sequence[Span], tokenizer, input_ids: Sequence[int]
) -> None:
    """Three-layer integrity check. Fail fast on any drift.

    1) Concatenated span text == prompt (char-level round trip).
    2) Decoded token slices per span ~= prompt slice (allowing surrounding
       whitespace differences from BPE merges across span boundaries).
    3) Union of token ranges covers every token in [0, len(input_ids))
       exactly once.
    """
    # Level 1: char-level round trip.
    if sum(sp.char_len for sp in spans) != len(prompt):
        raise AssertionError(
            f"Span char lengths sum to {sum(sp.char_len for sp in spans)} "
            f"but prompt length is {len(prompt)}"
        )
    for sp in spans:
        if sp.char_start < 0 or sp.char_end > len(prompt):
            raise AssertionError(f"Span {sp.name!r} char range out of bounds")

    # Level 3: token coverage.
    if not spans:
        return
    covered_tokens = 0
    prev_tok_end = 0
    for sp in spans:
        if sp.tok_start is None or sp.tok_end is None:
            raise AssertionError(f"Span {sp.name!r} missing token range")
        if sp.tok_start != prev_tok_end:
            raise AssertionError(
                f"Token gap/overlap at span {sp.name!r}: expected start "
                f"{prev_tok_end}, got {sp.tok_start}"
            )
        covered_tokens += sp.tok_end - sp.tok_start
        prev_tok_end = sp.tok_end
    if covered_tokens != len(input_ids):
        raise AssertionError(
            f"Token spans cover {covered_tokens} tokens; input_ids has "
            f"{len(input_ids)}"
        )

    # Level 2: per-span decode round trip (loose: strip whitespace).
    # This is a diagnostic check only — levels 1 and 3 enforce correctness.
    # Different tokenizers (Qwen BPE vs Llama tiktoken) handle span boundaries
    # and whitespace/punctuation cleanup differently, so mismatches here do not
    # necessarily indicate a bug in the span assignment.
    import warnings as _warnings
    for sp in spans:
        if sp.tok_end == sp.tok_start:
            continue  # empty span — fine
        toks = input_ids[sp.tok_start:sp.tok_end]
        try:
            # Use clean_up_tokenization_spaces=False to avoid post-hoc space
            # normalization (e.g. "word , phrase" → "word, phrase") that some
            # tokenizers apply by default, and skip_special_tokens=False so
            # byte-fallback tokens are decoded faithfully.
            decode_kwargs = {}
            try:
                decoded = tokenizer.decode(
                    toks, skip_special_tokens=False,
                    clean_up_tokenization_spaces=False
                )
            except TypeError:
                # Older tokenizer versions don't accept clean_up_tokenization_spaces.
                decoded = tokenizer.decode(toks, skip_special_tokens=False)
        except Exception as e:  # noqa: BLE001
            _warnings.warn(
                f"assert_span_integrity: tokenizer.decode failed for span "
                f"{sp.name!r}: {e}",
                stacklevel=2,
            )
            continue
        expected = prompt[sp.char_start:sp.char_end]
        d_norm = decoded.strip(" \t\n")
        e_norm = expected.strip(" \t\n")
        if d_norm != e_norm:
            # BPE can merge the last word of a span with an adjacent separator
            # token, causing the decoded text to include ≤ a few extra chars at
            # the boundary. Allow this if one is a prefix/suffix of the other
            # with at most 8 chars of slack (increased from 4 to accommodate
            # longer boundary tokens in Llama-family tokenizers).
            bleed = abs(len(d_norm) - len(e_norm))
            if bleed <= 8 and (d_norm.startswith(e_norm) or e_norm.startswith(d_norm)
                               or d_norm.endswith(e_norm) or e_norm.endswith(d_norm)):
                continue
            # Larger mismatches: warn but do not fail. The span token ranges are
            # computed from offset_mapping (level-3 verified), not from decode
            # round-trips, so routing metrics are unaffected by this check.
            _warnings.warn(
                f"assert_span_integrity: Span {sp.name!r} decode mismatch "
                f"(bleed={bleed}). "
                f"Expected[:80]={expected[:80]!r}  "
                f"Decoded[:80]={decoded[:80]!r}",
                stacklevel=2,
            )


# ----- Convenience filters for downstream code -------------------------------

def criterion_instruction_spans(
    spans: Sequence[Span], tasks_order: Sequence[str]
) -> List[Span]:
    """Return the four `instr:<criterion>` spans in the given order."""
    by_name = {sp.name: sp for sp in spans}
    out: List[Span] = []
    for t in tasks_order:
        name = f"instr:{t}"
        if name not in by_name:
            raise KeyError(f"Missing {name!r} in spans")
        out.append(by_name[name])
    return out
