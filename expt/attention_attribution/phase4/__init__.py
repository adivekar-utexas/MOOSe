"""Phase 4: head-ablation importance sweep.

For each (layer, head) pair on the task model: zero that head's
post-attention output, re-run the forward pass, and measure |Δlogit| at
each score position. The aggregate impact matrix identifies the subset of
heads that actually determine score output — enabling importance-weighted
aggregation in Phase 3 (via phase3/importance_agg.py + phase3_analyze_v2.py).

GQA note: Qwen3 uses grouped-query attention (num_query_heads ≠
num_kv_heads). Ablation happens at the query-head level on the post-attention
pre-`o_proj` tensor; KV grouping does not affect correctness because the
slice we zero belongs to one query head, not a KV head.
"""
