"""Phase 8: criterion-order permutation re-extract.

Small follow-up to test whether the fluency-attractor pattern observed in
SCC/CCC routing matrices (fluency column dominates non-fluency rows) is
driven by position bias (fluency is listed first in the prompt) vs.
content bias (fluency's instruction content attracts attention regardless
of position).

The experiment: re-run Phase 2 attention extraction with the criterion
order permuted in the prompt. If the attractor follows the position
(e.g. swap fluency→last, attractor becomes consistency-first), the bias
is positional. If the attractor stays with fluency despite reordering,
the bias is content-driven.

Implementation: reuses `phase2.extractor.extract_sample` verbatim — we
only permute the `tasks` list on the reconstructed `PromptTemplate` before
calling it.
"""
