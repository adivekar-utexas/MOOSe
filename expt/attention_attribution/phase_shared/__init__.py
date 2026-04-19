"""Shared helpers reused by phases 4, 6, 7.

Phase 2 is specialized for the task-model case: fixed four score-token
positions, fixed criterion order, fixed prompt assembly. The extensions all
need the same underlying capability — "given an input prefix and a
teacher-forced output, measure attention from a labeled set of output
positions to each labeled input span" — but with generic output grouping.
This package factors that capability out once so phases 4/6/7 don't each
re-implement the extractor glue.
"""
