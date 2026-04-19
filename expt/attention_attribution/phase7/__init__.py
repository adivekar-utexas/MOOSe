"""Phase 7: optimizer-LLM attention replay.

Tests whether the optimizer LLM routes attention to criterion X's gradient
when writing criterion X's new instruction. SSC is the primary target
because its input has clean per-criterion gradient structure (separate
gradients) while its output is combined (all four new instructions in one
JSON response).
"""
