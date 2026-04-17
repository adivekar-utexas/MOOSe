# Attention Attribution Experiment

Mechanistic attention analysis for "When Gradients Collide" — tests whether the
task model's attention is mis-routed across criterion-instruction spans under
combined multi-criteria prompts, and whether that routing tracks instruction
length asymmetry.

## Three-phase pipeline

| Phase | Environment | Cost | Purpose |
|------|-------------|------|---------|
| 1 | API (OpenRouter / Bedrock), no GPU | hours of API calls | Run TextGrad in each decomposition mode to produce optimized prompts |
| 2 | Local GPU (A100, 40+ GB recommended) | tens of minutes / mode | Load Qwen3-8B, extract attention at score-token positions for each mode's prompt on the test set |
| 3 | CPU | seconds | Aggregate into 4x4 routing matrices, leakage-by-layer plots, length-vs-mass scatter |

Phase 2 outputs per-mode long-format parquet files. Phase 3 reduces those to the
routing matrices and plots. Full attention matrices are never persisted.

## Prerequisites

Phase 1 only needs the base `requirements.txt`. Phase 2 additionally needs:

```bash
# Match to your CUDA version; instructions at https://pytorch.org/get-started/locally/
pip install 'torch>=2.3,<2.6' 'transformers>=4.45,<4.50' 'accelerate>=0.33,<1.2' 'safetensors>=0.4.5'
```

API key:

```bash
# Either export OPENROUTER_API_KEY or place it in the repo's _env file.
echo 'OPENROUTER_API_KEY=sk-or-...' > _env
```

Dataset parquets must exist at `expt/SummEval/SummEval-train.parquet` and
`expt/SummEval/SummEval-test.parquet`. If missing, run once:

```bash
cd expt && python setup_datasets.py --datasets SummEval
```

## Running

### Phase 1 — optimization sweep

```bash
python -m expt.attention_attribution.phase1_sweep \
    --modes SINGLE_TASK,SSS,SSC,SCC,CCC \
    --dataset SummEval --data-dir expt \
    --llm-family qwen3 --n-steps 12 --eval-every 1 \
    --train-batch-size 16 --eval-samples 100 \
    --output-dir expt/attention_attribution/runs \
    --seed 42
```

Writes per-mode run directories under `--output-dir` and a consolidated
`optimized_prompts.json` at its root. SINGLE_TASK launches 4 independent
single-criterion runs.

### Phase 2 — attention extraction

Per-mode GPU parallelism via `CUDA_VISIBLE_DEVICES`:

```bash
CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase2_extract \
    --artifact expt/attention_attribution/runs/optimized_prompts.json \
    --data-dir expt --modes SINGLE_TASK,CCC --n-samples 100 \
    --output-dir expt/attention_attribution/attn &
CUDA_VISIBLE_DEVICES=1 python -m expt.attention_attribution.phase2_extract \
    --artifact expt/attention_attribution/runs/optimized_prompts.json \
    --data-dir expt --modes SSS,SSC,SCC --n-samples 100 \
    --output-dir expt/attention_attribution/attn &
wait
```

Writes `<mode>.parquet` per mode under `--output-dir`.

### Phase 3 — analysis

```bash
python -m expt.attention_attribution.phase3_analyze \
    --phase2-dir expt/attention_attribution/attn \
    --modes SINGLE_TASK,SSS,SSC,SCC,CCC --head-agg max \
    --output-dir expt/attention_attribution/figures
```

Writes `<mode>_routing.{csv,png}`, `<mode>_leakage_by_layer.png`,
`length_vs_mass.png`, and `results.json`.

## Smoke test (recommended before the full run)

```bash
# Tiny sweep (<5 min on API)
python -m expt.attention_attribution.phase1_sweep \
    --modes SINGLE_TASK,CCC --n-steps 2 --eval-every 1 \
    --train-batch-size 4 --eval-samples 10 \
    --output-dir /tmp/aa_smoke/runs

# Tiny extraction (<5 min on A100)
CUDA_VISIBLE_DEVICES=0 python -m expt.attention_attribution.phase2_extract \
    --artifact /tmp/aa_smoke/runs/optimized_prompts.json \
    --data-dir expt --modes SINGLE_TASK,CCC \
    --n-samples 3 --layers 0,15,31 \
    --output-dir /tmp/aa_smoke/attn

# Unit tests (no GPU)
pytest expt/attention_attribution/tests/ -q

# Plots
python -m expt.attention_attribution.phase3_analyze \
    --phase2-dir /tmp/aa_smoke/attn --modes SINGLE_TASK,CCC \
    --output-dir /tmp/aa_smoke/figures
```

## Artifact schema — `optimized_prompts.json`

```json
{
  "dataset": "SummEval",
  "llm_family": "qwen3",
  "local_model_id": "Qwen/Qwen3-8B",
  "tasks_order": ["fluency", "relevance", "coherence", "consistency"],
  "task_output_formats": {"fluency": "1|2|3|4|5", "...": "..."},
  "input_col_labels": {"machine_summary": "Summary", "text": "Source Text"},
  "modes": {
    "SINGLE_TASK": {
      "kind": "single_task",
      "per_task": {
        "fluency":     {"skeleton": "...", "instruction": "...", "best_step": 9, "spearman": 0.61, "source_run_dir": "..."},
        "relevance":   {"...": "..."},
        "coherence":   {"...": "..."},
        "consistency": {"...": "..."}
      }
    },
    "CCC": {
      "kind": "multi_task",
      "skeleton": "...",
      "instructions": {"fluency": "...", "relevance": "...", "coherence": "...", "consistency": "..."},
      "best_step": 7,
      "spearman": 0.59,
      "source_run_dir": "..."
    },
    "...": "..."
  }
}
```

## Out of scope (deferred, clean module seams)

- Head ablation sweep (Exp G1 in `attention_attribution_exp.md`).
- Gradient-LLM and optimizer-LLM attention (Applications 2 and 3 in the exp doc).
- Length-normalized Condition 3.
- TransformerLens backend.

See `/Users/ashziz/.claude/plans/understand-the-code-in-dazzling-duckling.md`
for the full design rationale and file-level cross-references.
