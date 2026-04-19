"""Phase 6: gradient-LLM attention replay.

For SCC-mode runs (separate loss, combined gradient), measure whether the
gradient LLM routes attention to the correct per-criterion loss section
when writing the part of the combined gradient that discusses that
criterion.

The actual gradient LLM at training was Qwen3-235B via OpenRouter. Phase 6
uses Qwen3-8B as a local surrogate — document this caveat loudly in the
output.
"""
