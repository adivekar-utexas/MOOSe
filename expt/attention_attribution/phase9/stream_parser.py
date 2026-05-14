"""Online detector: is the NEXT generated token a criterion's score value?

We pattern-match the running decoded text against `"<criterion>": ` (with
tolerant whitespace). Whenever the pattern is found to end at the current
buffer tail, the next generated token is by construction the value for that
criterion under the canonical JSON layout pinned by
`phase2.teacher_forced_output.build_forced_completion`:

    json.dumps(payload, separators=(", ", ": "))  ->  '"<key>": <value>, ...'

The detector tracks already-fired criteria so we don't double-fire if the
model emits the same key twice (a known failure mode under unusual prompts).
"""

from __future__ import annotations

import re
from typing import Iterable, Optional


class StreamScoreDetector:
    """Stateful online detector for "<criterion>": value-position events."""

    def __init__(self, criteria: Iterable[str]):
        self._criteria = list(criteria)
        # Anchor the pattern with `$` so we only fire when the buffer's TAIL
        # is `": "`. Tolerant of whitespace around the colon and after.
        self._patterns = {
            c: re.compile(r'"' + re.escape(c) + r'"\s*:\s*$')
            for c in self._criteria
        }
        self._fired: set = set()

    def reset(self) -> None:
        """Forget all previously fired criteria. Call once per sample."""
        self._fired.clear()

    @property
    def fired(self) -> frozenset:
        return frozenset(self._fired)

    def observe(self, decoded_text: str) -> Optional[str]:
        """Return the criterion name iff its pattern just completed at tail.

        Each criterion fires at most once per `reset()` cycle.
        """
        for c, pat in self._patterns.items():
            if c in self._fired:
                continue
            if pat.search(decoded_text):
                self._fired.add(c)
                return c
        return None
