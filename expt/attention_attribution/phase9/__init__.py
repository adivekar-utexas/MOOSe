"""Phase 9: custom_mask_mitigation.

Online autoregressive generation with a dynamically updated 4D attention mask.
At each generation step we pattern-match the running decoded text; once we
detect that the next token will be criterion c's score value, we additively
block attention from that predicting query to every OTHER criterion's
instruction-span tokens. The intervention is inference-time only.

Three publishable outcomes (accuracy up / unchanged / down) — see the plan
file under "EXTENSION: Phase 9 — custom_mask_mitigation" for the framing.
"""
