"""Phase 5: length-normalized Condition 3 via deterministic neutral-filler padding.

The experiment doc's causal test for the length-asymmetry hypothesis. Each
criterion's optimized instruction is preserved byte-for-byte; shorter
instructions are padded with a criterion-neutral filler string until all
four criteria in a mode reach uniform length. Then re-run Phase 2/Phase 3
on the padded artifact to measure whether routing improves.

Why not LLM paraphrasing: LLM rewrites change content *and* length
simultaneously, making any routing change impossible to attribute to
length alone. Filler-padding isolates length as the sole manipulated
variable, preserves content perfectly, and is byte-reproducible across
runs. See `padder.py` for details.
"""
