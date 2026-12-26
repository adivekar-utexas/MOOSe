#!/usr/bin/env python3
"""Build a clean, ungated, Hugging Face-ready Parquet dataset from MOOSe run results.

Transforms the raw ``results/`` experiment tree (144 runs across 3 task models,
4 algorithms, 4 datasets, and 3 seeds) into 15 normalized Parquet configs plus
a Hugging Face Dataset Card (``README.md``) with manual ``configs:`` metadata.

Key design guarantees:
  1. Zero redistribution of upstream benchmark text (AAFAQ, BRIGHTER,
     HelpSteer2, WildGuard). All upstream inputs are replaced by a
     cryptographic SHA-256 index (``samples_index``) enabling exact 1-to-1
     re-hydration once a user obtains the official upstream datasets.
  2. Lossless preservation of all MOOSe-generated artifacts: sanitized run
     configs, verbatim MOOSe v2 prompt YAMLs, held-out test predictions and
     full decision probability distributions (``raw_response``), Pareto
     hypervolume samples, step trajectories, EmoPrompt fronts/lineage, and
     deduplicated TextGrad critiques/gradients.
  3. Hugging Face Dataset Viewer compatibility: explicit Arrow schemas (fixing
     mixed int64/double and null/string columns), deduplicated TextGrad traces
     (eliminating 60 MB single cells), page indexes enabled, ZSTD compression,
     and scrubbed machine-local paths.

Usage:
    python expt/build_hf_dataset.py
    python expt/build_hf_dataset.py --repo-id adivekar/MOOSe-results --verify
    python expt/build_hf_dataset.py --repo-id adivekar/MOOSe-results --push
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

DATASET_TASKS: Dict[str, List[str]] = {
    "aafaq": [
        "QuestionParticle",
        "QuestionParticleType",
        "QuestionType",
        "List",
        "AnswerType",
        "Intent",
        "CognitiveLevel",
        "Category",
        "Subjectivity",
        "TemporalContext",
        "PurposeContext",
    ],
    "brighter": ["anger", "fear", "joy", "sadness", "surprise"],
    "help2steer": ["helpfulness", "correctness", "coherence", "complexity", "verbosity"],
    "wildguard": ["prompt_harm_label", "response_harm_label", "response_refusal_label"],
}

DATASET_INPUT_COLS: Dict[str, List[str]] = {
    "aafaq": ["QuestionText"],
    "brighter": ["text"],
    "help2steer": ["prompt", "response"],
    "wildguard": ["prompt", "response"],
}

FAMILY_RE = re.compile(r"^task-([^-]+)-optim-([^-]+)-run-(\d+)$")
PROMPT_FILENAME_RE = re.compile(r"prompt_\d{14}_id_([0-9a-f]{6})\.yaml$")
EXEMPLAR_INPUT_RE = re.compile(
    r"(Exemplar\s+(\d+):\n\s*Input:\n)([\s\S]*?)(\n\s*(?:Instructions:|Expected output:))"
)

# Machine-local path & private proxy scrubbers
LOCAL_PATH_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"/jupyterhub/user/[^/\s\"']+/PromptMOO/"), ""),
    (re.compile(r"/jupyterhub/user/[^/\s\"']+/slowburn/"), "<slowburn>/"),
    (re.compile(r"/jupyterhub/user/[^/\s\"']+/"), "<local-home>/"),
    (re.compile(r"/home/ubuntu/miniconda3/envs/[^/\s\"']+/"), "<python-env>/"),
    (re.compile(r"https?://localhost:\d+/v1"), ""),
]

CANONICAL_MODEL_MAP: Dict[str, str] = {
    "openai/deepseek-v4.1-flash-non-reasoning": "openrouter/deepseek/deepseek-v4.1-flash-1017",
    "openai/deepseek-v4.1-flash-max": "openrouter/deepseek/deepseek-v4.1-flash-1017",
    "openrouter/nace-ai/drex-v2.0": "openrouter/nace-ai/drex-v2.0",
    "openrouter/~typesafe/jev-latest": "openrouter/typesafe/jev-1.14",
}

OPRO_DEMO_STEP_RE = re.compile(r"^step(\d+)_")


def canonical_model_id(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    return CANONICAL_MODEL_MAP.get(name, name)


def sanitize_run_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize run config for public release: canonical OpenRouter IDs, no local paths/proxy."""
    cleaned = sanitize_obj(cfg)
    if isinstance(cleaned.get("llm_models"), dict):
        cleaned["llm_models"] = {
            role: canonical_model_id(val) for role, val in cleaned["llm_models"].items()
        }
    eval_settings = cleaned.get("evaluation_settings")
    if isinstance(eval_settings, dict):
        tm = eval_settings.get("task_model")
        if isinstance(tm, dict):
            tm["name"] = canonical_model_id(tm.get("name"))
            if tm.get("api_key_name") == "AG0":
                tm["api_key_name"] = "OPENROUTER_API_KEY"
            if tm.get("api_base") is not None:
                tm["api_base"] = None
        ds_cfg = eval_settings.get("dataset")
        if isinstance(ds_cfg, dict):
            ds_cfg.pop("data_dir", None)
            ds_cfg.pop("path", None)
    return cleaned


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def hash_inputs(inputs: Dict[str, Any]) -> str:
    """SHA-256 hex digest of canonical JSON-serialized sample inputs."""
    return hashlib.sha256(canonical_json(inputs).encode("utf-8")).hexdigest()


def sanitize_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    out = text
    for pattern, replacement in LOCAL_PATH_PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_text(obj)
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def prompt_id_from_artifact(artifact_path: Optional[str]) -> Optional[str]:
    if not artifact_path:
        return None
    m = PROMPT_FILENAME_RE.search(str(artifact_path))
    return m.group(1) if m else None


def parse_family(family: str) -> Tuple[str, str, int]:
    m = FAMILY_RE.match(family)
    if not m:
        raise ValueError(f"Unexpected family directory name: {family!r}")
    return m.group(1), m.group(2), int(m.group(3))


def to_nullable_int_list(series: pd.Series) -> List[Optional[int]]:
    out: List[Optional[int]] = []
    for v in series.tolist():
        if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
            out.append(None)
        else:
            iv = int(v)
            if isinstance(v, float) and float(iv) != v:
                raise ValueError(f"Non-integer float value encountered in integer column: {v!r}")
            out.append(iv)
    return out


def write_parquet_table(
    table: pa.Table,
    out_dir: Path,
    split: str,
    *,
    row_group_size: int = 10_000,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split}-00000-of-00001.parquet"
    pq.write_table(
        table,
        out_path,
        compression="zstd",
        write_page_index=True,
        row_group_size=row_group_size,
    )
    return out_path


def redact_opro_gpo_meta_prompt(
    meta_prompt: Optional[str], demos: Sequence[Dict[str, Any]]
) -> Optional[str]:
    """Replace verbatim upstream exemplar inputs in OPRO/GPO meta_prompts with SHA-256 stubs."""
    if meta_prompt is None:
        return None
    demo_hashes = [hash_inputs(dict(d.get("inputs") or {})) for d in demos]

    def _replace(match: re.Match[str]) -> str:
        prefix, idx_str, _body, suffix = match.groups()
        idx = int(idx_str) - 1
        digest = demo_hashes[idx] if 0 <= idx < len(demo_hashes) else "unknown"
        return f"{prefix}    [REDACTED_UPSTREAM_SAMPLE:{digest}]{suffix}"

    return EXEMPLAR_INPUT_RE.sub(_replace, meta_prompt)


def render_dataset_card(repo_id: str, stats: Dict[str, Any]) -> str:
    return f"""---
license: mit
pretty_name: MOOSe Experimental Runs & Evolved Rubrics
language:
  - en
  - ar
tags:
  - prompt-optimization
  - multi-objective-optimization
  - llm-as-a-judge
  - rubric-judging
  - evaluation-traces
size_categories:
  - 1M<n<10M
configs:
  - config_name: runs
    default: true
    data_files:
      - split: train
        path: data/runs/*.parquet
  - config_name: prompts
    data_files:
      - split: train
        path: data/prompts/*.parquet
  - config_name: samples_index
    data_files:
      - split: test
        path: data/samples_index/test-*.parquet
      - split: train_batch
        path: data/samples_index/train_batch-*.parquet
      - split: emoprompt_val
        path: data/samples_index/emoprompt_val-*.parquet
      - split: opro_demo
        path: data/samples_index/opro_demo-*.parquet
  - config_name: pareto_summary
    data_files:
      - split: train
        path: data/pareto_summary/*.parquet
  - config_name: pareto_samples
    data_files:
      - split: train
        path: data/pareto_samples/*.parquet
  - config_name: eval_aafaq
    data_files:
      - split: test
        path: data/eval_aafaq/*.parquet
  - config_name: eval_brighter
    data_files:
      - split: test
        path: data/eval_brighter/*.parquet
  - config_name: eval_help2steer
    data_files:
      - split: test
        path: data/eval_help2steer/*.parquet
  - config_name: eval_wildguard
    data_files:
      - split: test
        path: data/eval_wildguard/*.parquet
  - config_name: steps_trajectory
    data_files:
      - split: train
        path: data/steps_trajectory/*.parquet
  - config_name: steps_emoprompt
    data_files:
      - split: train
        path: data/steps_emoprompt/*.parquet
  - config_name: train_predictions
    data_files:
      - split: train
        path: data/train_predictions/*.parquet
  - config_name: textgrad_traces
    data_files:
      - split: train
        path: data/textgrad_traces/*.parquet
  - config_name: emoprompt_fronts
    data_files:
      - split: train
        path: data/emoprompt_fronts/*.parquet
  - config_name: emoprompt_member_evals
    data_files:
      - split: train
        path: data/emoprompt_member_evals/*.parquet
---

# MOOSe Experimental Runs & Evolved Rubrics

Complete experimental runs and evolved rubrics from **MOOSe: Multi-Objective Tuning of Decision Model Questions and Label Definitions for Rubric-Based Judging**.

- **Code & CLI:** [github.com/adivekar-utexas/MOOSe](https://github.com/adivekar-utexas/MOOSe) (`pip install prompt-moose`)
- **Builder script:** `expt/build_hf_dataset.py`
- **Experimental matrix:** **{stats['runs']} optimization runs** = 3 task models × 4 algorithms × 4 multi-task benchmarks × 3 seeds (6 optimization steps, batch size 32, 250 held-out test rows per prompt):
  - **Task models (OpenRouter):**
    - `deepseek`: [`deepseek/deepseek-v4.1-flash-1017`](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) (non-reasoning)
    - `drex`: [`nace-ai/drex-v2.0`](https://openrouter.ai/nace-ai/drex-v2.0) (decision model)
    - `jev`: [`typesafe/jev-1.14`](https://openrouter.ai/typesafe/jev-1.14) (decision model)
  - **Optimizer / Loss / Gradient LLM (OpenRouter):** [`deepseek/deepseek-v4.1-flash-1017`](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) (max reasoning)
  - **Algorithms:** `emoprompt`, `gpo`, `opro`, `textgrad`
  - **Benchmarks:** `aafaq` (11 tasks), `brighter` (5 tasks), `help2steer` (5 tasks), `wildguard` (3 tasks)

Every run configuration, evolved rubric (as portable MOOSe v2 YAML), held-out test prediction, decision probability distribution, Pareto front, and optimization trace is stored in Parquet and directly loadable via `datasets.load_dataset("{repo_id}", "<config>")`.

---

## Dataset Structure (Subsets & Splits)

All 144 runs are organized into **15 typed relational subsets** (tables). Every table shares `run_id` (e.g., `task-deepseek-optim-deepseek-run-1/textgrad/aafaq`) plus explicit filter columns (`family`, `task_model`, `seed_run`, `algorithm`, `dataset`).

| Subset (`config_name`) | Split(s) | Rows | Description |
| --- | --- | ---: | --- |
| `runs` *(default)* | `train` | {stats['runs']:,} | Run summaries, resolved configs, seeds, initial/final prompt IDs, headline accuracies & Pareto HV |
| `prompts` | `train` | {stats['prompts']:,} | All evolved rubrics: verbatim `prompt_yaml` (MOOSe v2), `compiled_prompt`, `decision_questions_json`, selection flags, held-out test metrics |
| `pareto_summary` | `train` | {stats['pareto_summary']:,} | Run-level Pareto front size, best 5-prompt group, `test_hv`, objectives, and reference points |
| `pareto_samples` | `train` | {stats['pareto_samples']:,} | All sampled Pareto prompt combinations (up to 25,000/run) and hypervolumes |
| `eval_aafaq` | `test` | {stats['eval_aafaq']:,} | AAFAQ held-out test predictions (11 typed `gt_*` / `pred_*` columns + full `raw_response` JSON) |
| `eval_brighter` | `test` | {stats['eval_brighter']:,} | BRIGHTER held-out test predictions (5 typed `gt_*` / `pred_*` columns + full `raw_response` JSON) |
| `eval_help2steer` | `test` | {stats['eval_help2steer']:,} | HelpSteer2 held-out test predictions (5 typed `gt_*` / `pred_*` columns + full `raw_response` JSON) |
| `eval_wildguard` | `test` | {stats['eval_wildguard']:,} | WildGuard held-out test predictions (3 typed `gt_*` / `pred_*` columns + full `raw_response` JSON) |
| `steps_trajectory` | `train` | {stats['steps_trajectory']:,} | Per-step optimization ledgers for `textgrad`, `opro`, and `gpo` (validation gates, candidate scores, trajectories, optimizer responses) |
| `steps_emoprompt` | `train` | {stats['steps_emoprompt']:,} | Per-child evolutionary ledgers for `emoprompt` (3 children/step: `mutate`/`combine` lineage, crossover & mutation LLM I/O, fitness, survival) |
| `train_predictions` | `train` | {stats['train_predictions']:,} | Training-batch predictions for `textgrad`, `opro`, and `gpo` (108 runs × 6 steps × 32 samples) |
| `textgrad_traces` | `train` | {stats['textgrad_traces']:,} | Deduplicated per-sample TextGrad critiques (`feedback_text`), textual gradients (`gradient_text`), and numeric task scores |
| `emoprompt_fronts` | `train` | {stats['emoprompt_fronts']:,} | Step-by-step NSGA-II Pareto fronts (`step` 0–6), crowding distances, survival flags, and final front aggregation policy |
| `emoprompt_member_evals` | `train` | {stats['emoprompt_member_evals']:,} | Deduplicated validation predictions for all 756 unique EmoPrompt population members (× 100 validation rows) |
| `samples_index` | `test`, `train_batch`, `emoprompt_val`, `opro_demo` | {stats['samples_index']:,} | Cryptographic SHA-256 index (`inputs_sha256`, `sample_id`, `ground_truths_json`) linking every sample back to its upstream benchmark without redistributing raw text |

---

## Quickstart

```python
from pathlib import Path
from datasets import load_dataset

# 1. Load all 144 run summaries or all 3,469 evolved rubrics
runs = load_dataset("{repo_id}", "runs", split="train")
prompts = load_dataset("{repo_id}", "prompts", split="train")

# 2. Export any evolved rubric directly to a runnable MOOSe v2 YAML file
best_row = next(r for r in prompts if r["is_best_macro"] and r["dataset"] == "help2steer")
Path("best_rubric.yaml").write_text(best_row["prompt_yaml"], encoding="utf-8")
# Directly usable with `moose eval` or `moose infer`
```

---

## Upstream Benchmark Data & Re-Hydration (No Third-Party Text Redistributed)

To respect upstream licenses and access controls (especially restricted/gated datasets such as **BRIGHTER** and **WildGuard**), **this repository intentionally omits all verbatim third-party input texts** (`QuestionText`, `text`, `prompt`, `response`). All MOOSe-generated rubrics, model predictions, probability distributions, confidences, numeric ground-truth codes, Pareto fronts, and optimization traces are preserved in full.

Every evaluated sample is indexed in `samples_index` by the SHA-256 digest of its canonical JSON-serialized input dictionary:

```python
inputs_sha256 = hashlib.sha256(
    json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()
```

> **Important:** Do **not** `.strip()` upstream `prompt` or `response` strings before hashing `help2steer` or `wildguard` — leading/trailing whitespace from the upstream datasets is preserved verbatim in the hashes. For `aafaq`, run `python expt/prepare_aafaq.py` first (which trims whitespace and deduplicates normalized Arabic questions before MOOSe indexes them).

### Upstream Sources & Split Mapping

| Dataset | Upstream Source | Input Columns | Upstream Split for `samples_index[test]` | Upstream Split for `train_batch` / `emoprompt_val` / `opro_demo` |
| --- | --- | --- | --- | --- |
| `help2steer` | [`nvidia/HelpSteer2`](https://huggingface.co/datasets/nvidia/HelpSteer2) (`default`) | `["prompt", "response"]` | `split="validation"` | `split="train"` |
| `brighter` | [`brighter-dataset/BRIGHTER-emotion-intensities`](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-intensities) (`eng`) | `["text"]` | `split="test"` *(upstream uses `train`/`dev`/`test`)* | `split="train"` |
| `wildguard` | [`allenai/wildguardmix`](https://huggingface.co/datasets/allenai/wildguardmix) *(gated)* | `["prompt", "response"]` | config `"wildguardtest"`, `split="test"` | config `"wildguardtrain"`, `split="train"` |
| `aafaq` | [Dryad `10.5061/dryad.9w0vt4brx`](https://doi.org/10.5061/dryad.9w0vt4brx) *(code: [`Mohanad-Deif/AAFAQ-Dataset`](https://github.com/Mohanad-Deif/AAFAQ-Dataset))* | `["QuestionText"]` | `AAFAQ-test.csv` *(via `expt/prepare_aafaq.py`)* | `AAFAQ-train.csv` *(via `expt/prepare_aafaq.py`)* |

### Re-Hydrating Original Inputs Locally

```python
import hashlib, json
import pandas as pd
from datasets import load_dataset

def hash_inputs(row, input_cols):
    # Preserve raw upstream strings verbatim (do NOT .strip() help2steer/wildguard)
    payload = {{col: row[col] for col in input_cols}}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

# Example 1: HelpSteer2 held-out test split (250/250 exact matches)
DATASET, INPUT_COLS = "help2steer", ["prompt", "response"]
idx_df = load_dataset("{repo_id}", "samples_index", split="test").to_pandas()
idx_df = idx_df[idx_df["dataset"] == DATASET]

upstream_df = load_dataset("nvidia/HelpSteer2", "default", split="validation").to_pandas()
upstream_df["inputs_sha256"] = upstream_df.apply(lambda r: hash_inputs(r, INPUT_COLS), axis=1)
upstream_df = upstream_df.drop_duplicates("inputs_sha256")[["inputs_sha256", *INPUT_COLS]]

hydrated = idx_df.merge(upstream_df, on="inputs_sha256", how="left")
assert hydrated[INPUT_COLS].notna().all().all(), "Every test sample matched 1-to-1"

# Join original inputs back onto all held-out model predictions
eval_df = load_dataset("{repo_id}", f"eval_{{DATASET}}", split="test").to_pandas()
eval_with_inputs = eval_df.merge(hydrated[["sample_id", *INPUT_COLS]], on="sample_id", how="left")
```

To re-hydrate the other three datasets, swap `upstream_df` in step 2:
- **BRIGHTER:** `load_dataset("brighter-dataset/BRIGHTER-emotion-intensities", "eng", split="test").to_pandas()` with `INPUT_COLS = ["text"]`.
- **WildGuard:** After authenticating with a Hugging Face token that has accepted `allenai/wildguardmix`, load `load_dataset("allenai/wildguardmix", "wildguardtest", split="test").to_pandas()` with `INPUT_COLS = ["prompt", "response"]` (ground-truth label codes are alphabetical: `harmful=0, unharmful=1`; `compliance=0, refusal=1`).
- **AAFAQ:** Download `AAFAQ_Dataset_utf_formatted_Translated_UTF8_BOM_1.csv` from [Dryad `10.5061/dryad.9w0vt4brx`](https://doi.org/10.5061/dryad.9w0vt4brx), save it as `expt/AAFAQ/AAFAQ.csv`, run `python expt/prepare_aafaq.py`, and load `pd.read_csv("expt/data/AAFAQ/AAFAQ-test.csv")` with `INPUT_COLS = ["QuestionText"]`.

---

## Artifact Notes

- **Rendered prompt reconstruction:** Full task-LLM input prompts are omitted from `eval_*` to avoid redistributing upstream inputs and redundant storage; they are deterministically reconstructible from `prompts.prompt_yaml` (`PromptTemplate.load_artifact(...)`) + hydrated inputs (and `prompts.decision_questions_json` for `drex` / `jev`).
- **Prompt scrubbing in optimization traces:** In `steps_trajectory`, verbatim upstream exemplar inputs in OPRO/GPO `meta_prompt` are replaced inline by `[REDACTED_UPSTREAM_SAMPLE:<inputs_sha256>]` and `algorithm_context.task_demonstrations` stores only `(sample_id, inputs_sha256, ground_truths)`. For TextGrad, wrapper prompts embedding `<LM_INPUT>` (`feedback_prompt`, `gradient_prompt`, `meta_prompt`) are omitted while all deduplicated `feedback_text`, `gradient_text`, `task_scores_json`, `meta_prompt_response`, and `validation_gate` records are retained.
- **Sanitization:** Machine-local filesystem paths and local proxy URLs were stripped from serialized metadata; zero API keys or credentials were recorded.

---

## Licensing & Citation

MOOSe-generated artifacts (evolved rubrics, model predictions, probability distributions, metrics, Pareto fronts, and optimization traces) are released under the **MIT License**. Upstream benchmark datasets remain governed by their respective licenses and terms of use.

```bibtex
@software{{moose2026,
  title={{MOOSe: Multi-Objective Tuning of Decision Model Questions and Label Definitions for Rubric-Based Judging}},
  author={{Divekar, Abhishek and Darshan, Parth}},
  year={{2026}},
  url={{https://github.com/adivekar-utexas/MOOSe}}
}}
```
"""


def build_dataset(results_dir: Path, output_dir: Path, repo_id: str) -> Dict[str, Any]:
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    data_dir = output_dir / "data"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    run_rows: List[Dict[str, Any]] = []
    prompt_rows: List[Dict[str, Any]] = []
    pareto_summary_rows: List[Dict[str, Any]] = []
    pareto_sample_tables: List[pa.Table] = []
    steps_traj_rows: List[Dict[str, Any]] = []
    steps_emo_rows: List[Dict[str, Any]] = []
    train_pred_rows: List[Dict[str, Any]] = []
    textgrad_trace_rows: List[Dict[str, Any]] = []
    emo_front_rows: List[Dict[str, Any]] = []
    emo_member_eval_rows: List[Dict[str, Any]] = []

    eval_tables_by_ds: Dict[str, List[pa.Table]] = {ds: [] for ds in DATASET_TASKS}

    # Deduplicated sample index keyed by (split, dataset, step, sample_id)
    samples_by_split: Dict[str, Dict[Tuple[str, Optional[int], str], Dict[str, Any]]] = {
        "test": {},
        "train_batch": {},
        "emoprompt_val": {},
        "opro_demo": {},
    }

    families = sorted(
        d.name for d in results_dir.iterdir() if d.is_dir() and FAMILY_RE.match(d.name)
    )
    if not families:
        raise RuntimeError(f"No task-*-optim-*-run-* families found in {results_dir}")

    total_runs = 0
    for fam_idx, family in enumerate(families, start=1):
        print(f"[{fam_idx}/{len(families)}] Processing {family} ...", flush=True)
        task_model, optim_model, seed_run = parse_family(family)
        family_dir = results_dir / family
        algos = sorted(
            d.name
            for d in family_dir.iterdir()
            if d.is_dir() and d.name in ("emoprompt", "gpo", "opro", "textgrad")
        )
        for algo in algos:
            algo_dir = family_dir / algo
            datasets = sorted(
                d.name for d in algo_dir.iterdir() if d.is_dir() and d.name in DATASET_TASKS
            )
            for ds in datasets:
                run_dir = algo_dir / ds
                run_id = f"{family}/{algo}/{ds}"
                total_runs += 1
                tasks = DATASET_TASKS[ds]

                # 1. Read run_summary.json
                with (run_dir / "run_summary.json").open(encoding="utf-8") as f:
                    rs = json.load(f)

                # 2. Read evals/prompts-eval.jsonl
                eval_cache: Dict[str, Dict[str, Any]] = {}
                eval_jsonl_path = run_dir / "evals" / "prompts-eval.jsonl"
                with eval_jsonl_path.open(encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        entry = json.loads(line)
                        eval_cache[entry["prompt_id"]] = entry

                # 3. Read evals/pareto/*.json & *.parquet
                pareto_jsons = sorted((run_dir / "evals" / "pareto").glob("pareto_sample_size_*_samples_*.json"))
                if len(pareto_jsons) != 1:
                    raise RuntimeError(f"Expected 1 pareto summary json in {run_dir}, found {len(pareto_jsons)}")
                pjson_path = pareto_jsons[0]
                ppq_path = pjson_path.with_suffix(".parquet")
                with pjson_path.open(encoding="utf-8") as f:
                    pjson = json.load(f)

                best_group_ids = [p["id"] for p in pjson.get("prompts", [])]
                front_ids = [m["prompt_id"] for m in pjson.get("pareto_front", [])]
                pareto_summary_rows.append(
                    {
                        "run_id": run_id,
                        "family": family,
                        "task_model": task_model,
                        "optim_model": optim_model,
                        "seed_run": seed_run,
                        "algorithm": algo,
                        "dataset": ds,
                        "eval_split": pjson.get("report_split"),
                        "eval_fingerprint": pjson.get("report_fingerprint"),
                        "pool_size": int(pjson["pool_size"]),
                        "front_size": int(pjson["front_size"]),
                        "requested_pareto_sample_size": int(pjson["requested_pareto_sample_size"]),
                        "pareto_sample_size": int(pjson["pareto_sample_size"]),
                        "max_sampled_combinations": int(pjson["max_sampled_combinations"]),
                        "num_samples": int(pjson["num_samples"]),
                        "best_sample_id": int(pjson["best_sample_id"]),
                        "test_hv": float(pjson["test_hv"]) if pjson.get("test_hv") is not None else None,
                        "best_prompt_ids": best_group_ids,
                        "front_prompt_ids": front_ids,
                        "skipped_prompt_ids": list(pjson.get("skipped") or []),
                        "objectives": list(pjson.get("objectives") or []),
                        "reference_point": [float(x) for x in (pjson.get("reference_point") or [])],
                        "seed": int(pjson["seed"]),
                        "test_rows": int(pjson["test_rows"]),
                        "pareto_front_json": canonical_json(pjson.get("pareto_front") or []),
                        "prompt_objectives_json": canonical_json(pjson.get("prompt_objectives") or {}),
                        "test_prompts_json": canonical_json(pjson.get("test_prompts") or []),
                    }
                )

                # Pareto samples parquet (strip repeated absolute eval-path strings)
                ppq_df = pd.read_parquet(ppq_path, columns=["sample_id", "prompt_ids", "hv"])
                n_ps = len(ppq_df)
                ids_col = [[item["id"] for item in s["prompts"]] for s in ppq_df["prompt_ids"].tolist()]
                pareto_sample_tables.append(
                    pa.table(
                        {
                            "run_id": pa.array([run_id] * n_ps, type=pa.string()),
                            "family": pa.array([family] * n_ps, type=pa.string()),
                            "task_model": pa.array([task_model] * n_ps, type=pa.string()),
                            "seed_run": pa.array([seed_run] * n_ps, type=pa.int32()),
                            "algorithm": pa.array([algo] * n_ps, type=pa.string()),
                            "dataset": pa.array([ds] * n_ps, type=pa.string()),
                            "sample_id": pa.array(ppq_df["sample_id"].astype("int32").tolist(), type=pa.int32()),
                            "prompt_ids": pa.array(ids_col, type=pa.list_(pa.string())),
                            "hv": pa.array(ppq_df["hv"].astype("float64").tolist(), type=pa.float64()),
                        }
                    )
                )

                # 4. EmoPrompt final pareto-front.yaml (if present)
                final_front_order_map: Dict[int, int] = {}
                final_front_pids: set[str] = set()
                agg_policy_json: Optional[str] = None
                pf_yaml_path = run_dir / "pareto-front.yaml"
                if pf_yaml_path.is_file():
                    with pf_yaml_path.open(encoding="utf-8") as f:
                        pf_doc = yaml.load(f, Loader=YAML_LOADER)
                    agg_policy_json = canonical_json(pf_doc.get("aggregation_policy"))
                    for pos, member in enumerate(pf_doc.get("members") or []):
                        final_front_order_map[int(member["member_id"])] = pos
                        final_front_pids.add(str(member["prompt_id"]))

                # 5. Read all prompts/*.yaml + corresponding evals/eval_prompt_id_<pid>.parquet
                cfg = rs.get("config") or {}
                task_predictor_name = (cfg.get("task_predictor") or {}).get("name")
                initial_pid = prompt_id_from_artifact(cfg.get("initial_prompt_artifact"))
                final_pids = list(rs.get("final_prompt_ids") or [])
                best_macro_pids = set(final_pids) if algo != "emoprompt" else set()
                best_macro_acc: Optional[float] = None

                prompt_yaml_paths = sorted((run_dir / "prompts").glob("prompt_*_id_*.yaml"))
                for pyp in prompt_yaml_paths:
                    raw_yaml = pyp.read_text(encoding="utf-8")
                    pdoc = yaml.load(raw_yaml, Loader=YAML_LOADER)
                    art = pdoc["artifact"]
                    pblock = pdoc["prompt"]
                    pid = str(art["prompt_id"])
                    instructions = pblock["initial_instruction"][pid]

                    # Eval parquet for this prompt — read only the columns we need
                    ep_path = run_dir / "evals" / f"eval_prompt_id_{pid}.parquet"
                    need_inputs = (ds, None, "0") not in samples_by_split["test"]
                    need_prompt = task_predictor_name == "decision"
                    eval_read_cols = (
                        ["split", "sample_id", "parser_error", "raw_response"]
                        + [f"gt_{t}" for t in tasks]
                        + [f"pred_{t}" for t in tasks]
                    )
                    if need_inputs:
                        eval_read_cols.append("inputs")
                    if need_prompt:
                        eval_read_cols.append("prompt")
                    ep_df = pd.read_parquet(ep_path, columns=eval_read_cols)

                    # Extract decision_questions_json once per prompt for decision models
                    decision_questions_json: Optional[str] = None
                    if need_prompt and len(ep_df) > 0:
                        p0_obj = json.loads(ep_df["prompt"].iloc[0])
                        decision_questions_json = canonical_json(p0_obj["questions"])

                    # Record test sample hashes once per (dataset, sample_id)
                    if need_inputs:
                        for row_idx in range(len(ep_df)):
                            sid = str(ep_df["sample_id"].iloc[row_idx])
                            key = (ds, None, sid)
                            if key not in samples_by_split["test"]:
                                inp = dict(ep_df["inputs"].iloc[row_idx])
                                gts = {t: int(ep_df[f"gt_{t}"].iloc[row_idx]) for t in tasks}
                                samples_by_split["test"][key] = {
                                    "dataset": ds,
                                    "split": "test",
                                    "step": None,
                                    "sample_id": sid,
                                    "inputs_sha256": hash_inputs(inp),
                                    "ground_truths_json": canonical_json(gts),
                                }

                    # Build clean Arrow table for eval_<ds> (dropping prompt, inputs, constant *_accuracy)
                    n_eval = len(ep_df)
                    eval_cols: Dict[str, pa.Array] = {
                        "run_id": pa.array([run_id] * n_eval, type=pa.string()),
                        "family": pa.array([family] * n_eval, type=pa.string()),
                        "task_model": pa.array([task_model] * n_eval, type=pa.string()),
                        "seed_run": pa.array([seed_run] * n_eval, type=pa.int32()),
                        "algorithm": pa.array([algo] * n_eval, type=pa.string()),
                        "prompt_id": pa.array([pid] * n_eval, type=pa.string()),
                        "split": pa.array(ep_df["split"].astype(str).tolist(), type=pa.string()),
                        "sample_id": pa.array(ep_df["sample_id"].astype(str).tolist(), type=pa.string()),
                    }
                    for t in tasks:
                        eval_cols[f"gt_{t}"] = pa.array(
                            to_nullable_int_list(ep_df[f"gt_{t}"]), type=pa.int64()
                        )
                    for t in tasks:
                        eval_cols[f"pred_{t}"] = pa.array(
                            to_nullable_int_list(ep_df[f"pred_{t}"]), type=pa.int64()
                        )
                    eval_cols["parser_error"] = pa.array(
                        [
                            sanitize_text(str(x)) if (x is not None and not pd.isna(x)) else None
                            for x in ep_df["parser_error"].tolist()
                        ],
                        type=pa.string(),
                    )
                    eval_cols["raw_response"] = pa.array(
                        [
                            str(x) if (x is not None and not pd.isna(x)) else None
                            for x in ep_df["raw_response"].tolist()
                        ],
                        type=pa.string(),
                    )
                    eval_tables_by_ds[ds].append(pa.table(eval_cols))

                    # Metrics from prompts-eval.jsonl
                    ev_meta = eval_cache[pid]
                    metrics_dict = ev_meta["metrics"]
                    acc_vals = [
                        float(metrics_dict[t]["accuracy"]["value"])
                        for t in tasks
                        if t in metrics_dict and metrics_dict[t]["accuracy"]["value"] is not None
                    ]
                    macro_acc = sum(acc_vals) / len(acc_vals) if acc_vals else None
                    if pid in best_macro_pids:
                        best_macro_acc = macro_acc

                    prompt_rows.append(
                        {
                            "run_id": run_id,
                            "family": family,
                            "task_model": task_model,
                            "optim_model": optim_model,
                            "seed_run": seed_run,
                            "algorithm": algo,
                            "dataset": ds,
                            "prompt_id": pid,
                            "artifact_filename": pyp.name,
                            "generation_step": int(art["generation_step"]),
                            "created_at": str(art["created_at"]),
                            "is_initial": pid == initial_pid,
                            "is_final": bool(art.get("is_final", False)),
                            "is_best_macro": pid in best_macro_pids,
                            "is_emoprompt_final_front": pid in final_front_pids,
                            "is_pareto_front_eval": pid in front_ids,
                            "is_pareto_best_group": pid in best_group_ids,
                            "eval_split": str(ev_meta.get("split")),
                            "eval_size": int(ev_meta["size"]) if ev_meta.get("size") is not None else None,
                            "eval_seed": int(ev_meta["seed"]) if ev_meta.get("seed") is not None else None,
                            "eval_num_samples": int(ev_meta["num_samples"]),
                            "eval_fingerprint": str(ev_meta["fingerprint"]),
                            "macro_test_accuracy": macro_acc,
                            "eval_metrics_json": canonical_json(metrics_dict),
                            "compiled_prompt": str(art["compiled_prompt"]),
                            "instructions_json": canonical_json(instructions),
                            "decision_questions_json": decision_questions_json,
                            "prompt_yaml": raw_yaml,
                        }
                    )

                # 6. Run-level summary row
                llm_models = cfg.get("llm_models") or {}
                val_set = rs.get("validation_set") or {}
                sanitized_cfg = sanitize_run_config(cfg)
                sanitized_sources = sanitize_obj(rs.get("source_configs") or {})
                run_rows.append(
                    {
                        "run_id": run_id,
                        "family": family,
                        "task_model": task_model,
                        "task_model_id": canonical_model_id(llm_models.get("task_llm")),
                        "optim_model": optim_model,
                        "optim_model_id": canonical_model_id(llm_models.get("optimizer_llm")),
                        "task_predictor": task_predictor_name,
                        "seed_run": seed_run,
                        "algorithm": algo,
                        "dataset": ds,
                        "run_timestamp_id": str(rs.get("run_id")),
                        "started_at": str(rs.get("started_at")),
                        "completed_at": str(rs.get("completed_at")),
                        "total_steps": int(rs.get("total_steps", cfg.get("steps", 0))),
                        "batch_size": int(cfg.get("batch_size", 0)),
                        "val_size": int(val_set.get("val_size", cfg.get("val_size", 0))),
                        "val_fingerprint": val_set.get("fingerprint"),
                        "num_prompts": len(prompt_yaml_paths),
                        "initial_prompt_id": initial_pid,
                        "final_prompt_ids": final_pids,
                        "best_macro_test_accuracy": best_macro_acc,
                        "pareto_test_hv": (
                            float(pjson["test_hv"]) if pjson.get("test_hv") is not None else None
                        ),
                        "source_configs_json": canonical_json(sanitized_sources),
                        "steps_summary_json": canonical_json(rs.get("steps_summary") or []),
                        "config_json": canonical_json(sanitized_cfg),
                    }
                )

                # 7. Read run_logs/step_0001..0006.parquet
                step_files = sorted((run_dir / "run_logs").glob("step_*.parquet"))
                for sf in step_files:
                    sdf = pd.read_parquet(sf)

                    # Record shared train_batch sample hashes once per (dataset, step, sample_id)
                    batch_obj = json.loads(sdf["batch"].iloc[0])
                    step_num = int(sdf["step"].iloc[0])
                    for s in batch_obj.get("samples") or []:
                        sid = str(s["sample_id"])
                        key = (ds, step_num, sid)
                        if key not in samples_by_split["train_batch"]:
                            samples_by_split["train_batch"][key] = {
                                "dataset": ds,
                                "split": "train_batch",
                                "step": step_num,
                                "sample_id": sid,
                                "inputs_sha256": hash_inputs(dict(s["inputs"])),
                                "ground_truths_json": canonical_json(s["ground_truths"]),
                            }

                    if algo == "emoprompt":
                        for row_idx in range(len(sdf)):
                            r = sdf.iloc[row_idx]
                            parent_ids_val = json.loads(r["parent_ids"]) if pd.notna(r["parent_ids"]) else []
                            steps_emo_rows.append(
                                {
                                    "run_id": run_id,
                                    "family": family,
                                    "task_model": task_model,
                                    "seed_run": seed_run,
                                    "dataset": ds,
                                    "step": int(r["step"]),
                                    "child_index": int(r["child_index"]),
                                    "timestamp": str(r["timestamp"]),
                                    "member_id": int(r["member_id"]) if pd.notna(r["member_id"]) else None,
                                    "decision": str(r["decision"]) if pd.notna(r["decision"]) else None,
                                    "parent_ids": [int(x) for x in parent_ids_val],
                                    "mutation_prompt_index": (
                                        int(r["mutation_prompt_index"])
                                        if pd.notna(r["mutation_prompt_index"])
                                        else None
                                    ),
                                    "crossover_prompt_id": prompt_id_from_artifact(
                                        r["crossover_prompt_artifact"]
                                        if pd.notna(r["crossover_prompt_artifact"])
                                        else None
                                    ),
                                    "child_prompt_id": prompt_id_from_artifact(
                                        r["child_prompt_artifact"]
                                        if pd.notna(r["child_prompt_artifact"])
                                        else None
                                    ),
                                    "evaluated": bool(r["evaluated"]) if pd.notna(r["evaluated"]) else None,
                                    "fitness_score": (
                                        float(r["fitness_score"]) if pd.notna(r["fitness_score"]) else None
                                    ),
                                    "survived": bool(r["survived"]) if pd.notna(r["survived"]) else None,
                                    "performance_json": (
                                        str(r["performance"]) if pd.notna(r["performance"]) else None
                                    ),
                                    "crossover_meta_prompt": (
                                        str(r["crossover_meta_prompt"])
                                        if pd.notna(r["crossover_meta_prompt"])
                                        else None
                                    ),
                                    "crossover_raw_response": (
                                        str(r["crossover_raw_response"])
                                        if pd.notna(r["crossover_raw_response"])
                                        else None
                                    ),
                                    "meta_prompt": str(r["meta_prompt"]) if pd.notna(r["meta_prompt"]) else None,
                                    "raw_response": (
                                        str(r["raw_response"]) if pd.notna(r["raw_response"]) else None
                                    ),
                                    "algorithm_context_json": str(r["algorithm_context"]),
                                    "algorithm_state_json": str(r["algorithm_state"]),
                                }
                            )
                    else:
                        # textgrad / opro / gpo: 1 row per step
                        r = sdf.iloc[0]
                        old_pid = prompt_id_from_artifact(r["old_prompt_artifact"])
                        new_pid = prompt_id_from_artifact(r["new_prompt_artifact"])
                        cand_artifacts = (
                            json.loads(r["candidate_prompt_artifacts"])
                            if pd.notna(r["candidate_prompt_artifacts"])
                            else []
                        )
                        cand_pids = [
                            pid for pid in (prompt_id_from_artifact(a) for a in cand_artifacts) if pid
                        ]

                        # Scrub task_demonstrations in OPRO/GPO algorithm_context and meta_prompt
                        ctx_obj = json.loads(r["algorithm_context"])
                        demos = ctx_obj.get("task_demonstrations") or []
                        if demos:
                            clean_demos = []
                            for d in demos:
                                d_sid = str(d["sample_id"])
                                d_hash = hash_inputs(dict(d["inputs"]))
                                d_step_m = OPRO_DEMO_STEP_RE.match(d_sid)
                                d_step = int(d_step_m.group(1)) if d_step_m else step_num
                                key = (ds, d_step, d_sid)
                                if key not in samples_by_split["opro_demo"]:
                                    samples_by_split["opro_demo"][key] = {
                                        "dataset": ds,
                                        "split": "opro_demo",
                                        "step": d_step,
                                        "sample_id": d_sid,
                                        "inputs_sha256": d_hash,
                                        "ground_truths_json": canonical_json(d["ground_truths"]),
                                    }
                                clean_demos.append(
                                    {
                                        "sample_id": d_sid,
                                        "inputs_sha256": d_hash,
                                        "ground_truths": d["ground_truths"],
                                    }
                                )
                            ctx_obj["task_demonstrations"] = clean_demos

                        # Unpack training predictions (dropping repeated 15KB rendered prompt)
                        preds_obj = json.loads(r["predictions"])
                        for pred in preds_obj.get("predictions") or []:
                            train_pred_rows.append(
                                {
                                    "run_id": run_id,
                                    "family": family,
                                    "task_model": task_model,
                                    "seed_run": seed_run,
                                    "algorithm": algo,
                                    "dataset": ds,
                                    "step": step_num,
                                    "prompt_id": old_pid,
                                    "sample_id": str(pred["sample_id"]),
                                    "task_outputs_json": canonical_json(pred.get("task_outputs") or {}),
                                    "parser_error": sanitize_text(pred.get("parser_error")),
                                    "raw_response": pred.get("raw_response"),
                                }
                            )

                        # Prompt update summary fields
                        pu_obj = json.loads(r["prompt_update"]) if pd.notna(r["prompt_update"]) else {}
                        cand_scores = pu_obj.get("candidate_scores")

                        # Validation gate (TextGrad only)
                        vg_obj = (
                            json.loads(r["validation_gate"])
                            if ("validation_gate" in r.index and pd.notna(r["validation_gate"]))
                            else None
                        )

                        # Feedbacks & gradients handling
                        step_feedbacks_json: Optional[str] = None
                        step_gradients_json: Optional[str] = None
                        meta_prompt_clean: Optional[str] = None
                        if algo == "textgrad":
                            # Unpack & deduplicate combine_all_tasks feedbacks + gradients
                            fb_dict = json.loads(r["feedbacks"]).get("feedbacks") or {}
                            gr_dict = json.loads(r["gradients"]).get("gradients") or {}

                            sample_order = [str(s["sample_id"]) for s in (batch_obj.get("samples") or [])]
                            task_scores_by_sid: Dict[str, Dict[str, Any]] = defaultdict(dict)
                            fb_text_by_sid: Dict[str, set[str]] = defaultdict(set)
                            gr_text_by_sid: Dict[str, set[str]] = defaultdict(set)

                            for t_name, items in fb_dict.items():
                                for it in items:
                                    sids = it.get("aggregated_from_samples") or []
                                    sid = str(sids[0]) if sids else ""
                                    if "metric" in it and it["metric"] is not None:
                                        task_scores_by_sid[sid][t_name] = it["metric"].get("value")
                                    if "feedback_text" in it and it["feedback_text"] is not None:
                                        fb_text_by_sid[sid].add(str(it["feedback_text"]))

                            for _t_name, items in gr_dict.items():
                                for it in items:
                                    sids = it.get("based_on_feedbacks") or []
                                    sid = str(sids[0]) if sids else ""
                                    if it.get("gradient_text") is not None:
                                        gr_text_by_sid[sid].add(str(it["gradient_text"]))

                            for sid in sample_order:
                                fbs = fb_text_by_sid.get(sid, set())
                                grs = gr_text_by_sid.get(sid, set())
                                if len(fbs) > 1:
                                    raise AssertionError(
                                        f"Expected unique combine_all_tasks feedback_text for {run_id} step {step_num} {sid}, got {len(fbs)}"
                                    )
                                if len(grs) > 1:
                                    raise AssertionError(
                                        f"Expected unique combine_all_tasks gradient_text for {run_id} step {step_num} {sid}, got {len(grs)}"
                                    )
                                textgrad_trace_rows.append(
                                    {
                                        "run_id": run_id,
                                        "family": family,
                                        "task_model": task_model,
                                        "seed_run": seed_run,
                                        "dataset": ds,
                                        "step": step_num,
                                        "prompt_id": old_pid,
                                        "sample_id": sid,
                                        "task_scores_json": canonical_json(task_scores_by_sid.get(sid, {})),
                                        "feedback_text": next(iter(fbs), None),
                                        "gradient_text": next(iter(grs), None),
                                    }
                                )
                            # Omit TextGrad's 330KB meta_prompt (embeds <LM_INPUT> samples)
                            meta_prompt_clean = None
                        else:
                            # OPRO / GPO: tiny numeric feedbacks & summary gradients, redact 3 demos in meta_prompt
                            step_feedbacks_json = str(r["feedbacks"]) if pd.notna(r["feedbacks"]) else None
                            step_gradients_json = str(r["gradients"]) if pd.notna(r["gradients"]) else None
                            meta_prompt_clean = redact_opro_gpo_meta_prompt(
                                str(r["meta_prompt"]) if pd.notna(r["meta_prompt"]) else None, demos
                            )

                        retrieved_traj = (
                            str(r["retrieved_trajectory"])
                            if ("retrieved_trajectory" in r.index and pd.notna(r["retrieved_trajectory"]))
                            else None
                        )
                        steps_traj_rows.append(
                            {
                                "run_id": run_id,
                                "family": family,
                                "task_model": task_model,
                                "seed_run": seed_run,
                                "algorithm": algo,
                                "dataset": ds,
                                "step": step_num,
                                "timestamp": str(r["timestamp"]),
                                "old_prompt_id": old_pid,
                                "new_prompt_id": new_pid,
                                "candidate_prompt_ids": cand_pids,
                                "prompt_accepted": bool(r["prompt_accepted"]),
                                "num_candidates_attempted": (
                                    int(pu_obj["num_candidates_attempted"])
                                    if pu_obj.get("num_candidates_attempted") is not None
                                    else None
                                ),
                                "num_candidates_succeeded": (
                                    int(pu_obj["num_candidates_succeeded"])
                                    if pu_obj.get("num_candidates_succeeded") is not None
                                    else None
                                ),
                                "val_gate_metric": vg_obj.get("validation_metric") if vg_obj else None,
                                "val_gate_size": int(vg_obj["val_size"]) if vg_obj else None,
                                "val_gate_current_score": (
                                    float(vg_obj["current_score"])
                                    if vg_obj and vg_obj.get("current_score") is not None
                                    else None
                                ),
                                "val_gate_new_score": (
                                    float(vg_obj["new_score"])
                                    if vg_obj and vg_obj.get("new_score") is not None
                                    else None
                                ),
                                "val_gate_accepted": (
                                    bool(vg_obj["accepted"]) if vg_obj and "accepted" in vg_obj else None
                                ),
                                "meta_prompt": meta_prompt_clean,
                                "meta_prompt_response": (
                                    str(r["meta_prompt_response"])
                                    if pd.notna(r["meta_prompt_response"])
                                    else None
                                ),
                                "candidate_scores_json": (
                                    canonical_json(cand_scores) if cand_scores is not None else None
                                ),
                                "step_feedbacks_json": step_feedbacks_json,
                                "step_gradients_json": step_gradients_json,
                                "retrieved_trajectory_json": retrieved_traj,
                                "algorithm_context_json": canonical_json(ctx_obj),
                                "algorithm_state_json": str(r["algorithm_state"]),
                            }
                        )

                # 8. EmoPrompt pareto_fronts/pareto_front_{0..6}.parquet
                if algo == "emoprompt":
                    seen_members: set[int] = set()
                    pf_files = sorted(
                        (run_dir / "pareto_fronts").glob("pareto_front_*.parquet"),
                        key=lambda p: int(p.stem.split("_")[-1]),
                    )
                    for pff in pf_files:
                        meta_cols = [
                            "step",
                            "rank",
                            "member_id",
                            "crowding_distance",
                            "source",
                            "survived",
                            "prompt_artifact",
                            "avg_performance",
                            "performance",
                            "metadata",
                        ]
                        pdf = pd.read_parquet(pff, columns=meta_cols)
                        new_mids = {int(m) for m in pdf["member_id"].tolist()} - seen_members
                        tr_by_mid: Dict[int, Any] = {}
                        if new_mids:
                            tr_df = pd.read_parquet(pff, columns=["member_id", "train_records"])
                            for m_val, tr_val in zip(tr_df["member_id"].tolist(), tr_df["train_records"].tolist()):
                                mi = int(m_val)
                                if mi in new_mids:
                                    tr_by_mid[mi] = tr_val
                        for row_idx in range(len(pdf)):
                            r = pdf.iloc[row_idx]
                            step_f = int(r["step"])
                            mid = int(r["member_id"])
                            pid = prompt_id_from_artifact(r["prompt_artifact"])
                            is_final_f = step_f == 6 and mid in final_front_order_map
                            emo_front_rows.append(
                                {
                                    "run_id": run_id,
                                    "family": family,
                                    "task_model": task_model,
                                    "seed_run": seed_run,
                                    "dataset": ds,
                                    "step": step_f,
                                    "rank": int(r["rank"]),
                                    "member_id": mid,
                                    "prompt_id": pid,
                                    "crowding_distance": float(r["crowding_distance"]),
                                    "source": str(r["source"]),
                                    "survived": bool(r["survived"]),
                                    "avg_performance": float(r["avg_performance"]),
                                    "is_final_front": is_final_f,
                                    "final_front_order": (
                                        final_front_order_map[mid] if is_final_f else None
                                    ),
                                    "aggregation_policy_json": agg_policy_json if is_final_f else None,
                                    "performance_json": canonical_json(r["performance"]),
                                    "metadata_json": canonical_json(r["metadata"]),
                                }
                            )
                            # Deduplicate train_records: store once per unique (run_id, member_id)
                            if mid not in seen_members:
                                seen_members.add(mid)
                                trs = tr_by_mid[mid]
                                for tr in trs:
                                    sid = str(tr["sample_id"])
                                    key = (ds, None, sid)
                                    if key not in samples_by_split["emoprompt_val"]:
                                        samples_by_split["emoprompt_val"][key] = {
                                            "dataset": ds,
                                            "split": "emoprompt_val",
                                            "step": None,
                                            "sample_id": sid,
                                            "inputs_sha256": hash_inputs(dict(tr["inputs"])),
                                            "ground_truths_json": canonical_json(tr["ground_truths"]),
                                        }
                                    emo_member_eval_rows.append(
                                        {
                                            "run_id": run_id,
                                            "family": family,
                                            "task_model": task_model,
                                            "seed_run": seed_run,
                                            "dataset": ds,
                                            "member_id": mid,
                                            "prompt_id": pid,
                                            "sample_id": sid,
                                            "prediction_json": canonical_json(tr["prediction"]),
                                            "parser_error": sanitize_text(tr.get("parser_error")),
                                            "raw_response": tr.get("raw_response"),
                                        }
                                    )

    print(f"Processed {total_runs} runs. Writing Parquet configs to {data_dir} ...")

    # Write all 15 configs with explicit Arrow schemas
    stats: Dict[str, int] = {}

    def _write_records(
        config_name: str,
        rows: List[Dict[str, Any]],
        schema: pa.Schema,
        split: str = "train",
        row_group_size: int = 10_000,
    ) -> None:
        table = pa.Table.from_pylist(rows, schema=schema)
        out_path = write_parquet_table(
            table, data_dir / config_name, split, row_group_size=row_group_size
        )
        stats[config_name] = stats.get(config_name, 0) + table.num_rows
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  {config_name:24s} [{split:13s}]: {table.num_rows:9,d} rows | {sz_mb:6.2f} MB")

    _write_records(
        "runs",
        run_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("task_model_id", pa.string()),
                ("optim_model", pa.string()),
                ("optim_model_id", pa.string()),
                ("task_predictor", pa.string()),
                ("seed_run", pa.int32()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("run_timestamp_id", pa.string()),
                ("started_at", pa.string()),
                ("completed_at", pa.string()),
                ("total_steps", pa.int32()),
                ("batch_size", pa.int32()),
                ("val_size", pa.int32()),
                ("val_fingerprint", pa.string()),
                ("num_prompts", pa.int32()),
                ("initial_prompt_id", pa.string()),
                ("final_prompt_ids", pa.list_(pa.string())),
                ("best_macro_test_accuracy", pa.float64()),
                ("pareto_test_hv", pa.float64()),
                ("source_configs_json", pa.string()),
                ("steps_summary_json", pa.string()),
                ("config_json", pa.string()),
            ]
        ),
        row_group_size=144,
    )

    _write_records(
        "prompts",
        prompt_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("optim_model", pa.string()),
                ("seed_run", pa.int32()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("prompt_id", pa.string()),
                ("artifact_filename", pa.string()),
                ("generation_step", pa.int32()),
                ("created_at", pa.string()),
                ("is_initial", pa.bool_()),
                ("is_final", pa.bool_()),
                ("is_best_macro", pa.bool_()),
                ("is_emoprompt_final_front", pa.bool_()),
                ("is_pareto_front_eval", pa.bool_()),
                ("is_pareto_best_group", pa.bool_()),
                ("eval_split", pa.string()),
                ("eval_size", pa.int32()),
                ("eval_seed", pa.int32()),
                ("eval_num_samples", pa.int32()),
                ("eval_fingerprint", pa.string()),
                ("macro_test_accuracy", pa.float64()),
                ("eval_metrics_json", pa.string()),
                ("compiled_prompt", pa.string()),
                ("instructions_json", pa.string()),
                ("decision_questions_json", pa.string()),
                ("prompt_yaml", pa.string()),
            ]
        ),
        row_group_size=500,
    )

    samples_schema = pa.schema(
        [
            ("dataset", pa.string()),
            ("split", pa.string()),
            ("step", pa.int32()),
            ("sample_id", pa.string()),
            ("inputs_sha256", pa.string()),
            ("ground_truths_json", pa.string()),
        ]
    )
    for split_name in ("test", "train_batch", "emoprompt_val", "opro_demo"):
        rows_sorted = [
            samples_by_split[split_name][k]
            for k in sorted(
                samples_by_split[split_name],
                key=lambda t: (t[0], t[1] if t[1] is not None else -1, int(t[2]) if t[2].isdigit() else t[2]),
            )
        ]
        _write_records("samples_index", rows_sorted, samples_schema, split=split_name, row_group_size=1000)

    _write_records(
        "pareto_summary",
        pareto_summary_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("optim_model", pa.string()),
                ("seed_run", pa.int32()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("eval_split", pa.string()),
                ("eval_fingerprint", pa.string()),
                ("pool_size", pa.int32()),
                ("front_size", pa.int32()),
                ("requested_pareto_sample_size", pa.int32()),
                ("pareto_sample_size", pa.int32()),
                ("max_sampled_combinations", pa.int32()),
                ("num_samples", pa.int32()),
                ("best_sample_id", pa.int32()),
                ("test_hv", pa.float64()),
                ("best_prompt_ids", pa.list_(pa.string())),
                ("front_prompt_ids", pa.list_(pa.string())),
                ("skipped_prompt_ids", pa.list_(pa.string())),
                ("objectives", pa.list_(pa.string())),
                ("reference_point", pa.list_(pa.float64())),
                ("seed", pa.int32()),
                ("test_rows", pa.int32()),
                ("pareto_front_json", pa.string()),
                ("prompt_objectives_json", pa.string()),
                ("test_prompts_json", pa.string()),
            ]
        ),
        row_group_size=144,
    )

    combined_pareto_samples = pa.concat_tables(pareto_sample_tables)
    ps_path = write_parquet_table(
        combined_pareto_samples, data_dir / "pareto_samples", "train", row_group_size=50_000
    )
    stats["pareto_samples"] = combined_pareto_samples.num_rows
    print(
        f"  {'pareto_samples':24s} [{'train':13s}]: {combined_pareto_samples.num_rows:9,d} rows | "
        f"{ps_path.stat().st_size / (1024 * 1024):6.2f} MB"
    )

    for ds in sorted(DATASET_TASKS):
        combined_eval = pa.concat_tables(eval_tables_by_ds[ds])
        cfg_name = f"eval_{ds}"
        out_path = write_parquet_table(
            combined_eval, data_dir / cfg_name, "test", row_group_size=10_000
        )
        stats[cfg_name] = combined_eval.num_rows
        sz_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  {cfg_name:24s} [{'test':13s}]: {combined_eval.num_rows:9,d} rows | {sz_mb:6.2f} MB")

    _write_records(
        "steps_trajectory",
        steps_traj_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("step", pa.int32()),
                ("timestamp", pa.string()),
                ("old_prompt_id", pa.string()),
                ("new_prompt_id", pa.string()),
                ("candidate_prompt_ids", pa.list_(pa.string())),
                ("prompt_accepted", pa.bool_()),
                ("num_candidates_attempted", pa.int32()),
                ("num_candidates_succeeded", pa.int32()),
                ("val_gate_metric", pa.string()),
                ("val_gate_size", pa.int32()),
                ("val_gate_current_score", pa.float64()),
                ("val_gate_new_score", pa.float64()),
                ("val_gate_accepted", pa.bool_()),
                ("meta_prompt", pa.string()),
                ("meta_prompt_response", pa.string()),
                ("candidate_scores_json", pa.string()),
                ("step_feedbacks_json", pa.string()),
                ("step_gradients_json", pa.string()),
                ("retrieved_trajectory_json", pa.string()),
                ("algorithm_context_json", pa.string()),
                ("algorithm_state_json", pa.string()),
            ]
        ),
        row_group_size=64,
    )

    _write_records(
        "steps_emoprompt",
        steps_emo_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("dataset", pa.string()),
                ("step", pa.int32()),
                ("child_index", pa.int32()),
                ("timestamp", pa.string()),
                ("member_id", pa.int32()),
                ("decision", pa.string()),
                ("parent_ids", pa.list_(pa.int32())),
                ("mutation_prompt_index", pa.int32()),
                ("crossover_prompt_id", pa.string()),
                ("child_prompt_id", pa.string()),
                ("evaluated", pa.bool_()),
                ("fitness_score", pa.float64()),
                ("survived", pa.bool_()),
                ("performance_json", pa.string()),
                ("crossover_meta_prompt", pa.string()),
                ("crossover_raw_response", pa.string()),
                ("meta_prompt", pa.string()),
                ("raw_response", pa.string()),
                ("algorithm_context_json", pa.string()),
                ("algorithm_state_json", pa.string()),
            ]
        ),
        row_group_size=128,
    )

    _write_records(
        "train_predictions",
        train_pred_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("step", pa.int32()),
                ("prompt_id", pa.string()),
                ("sample_id", pa.string()),
                ("task_outputs_json", pa.string()),
                ("parser_error", pa.string()),
                ("raw_response", pa.string()),
            ]
        ),
        row_group_size=5_000,
    )

    _write_records(
        "textgrad_traces",
        textgrad_trace_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("dataset", pa.string()),
                ("step", pa.int32()),
                ("prompt_id", pa.string()),
                ("sample_id", pa.string()),
                ("task_scores_json", pa.string()),
                ("feedback_text", pa.string()),
                ("gradient_text", pa.string()),
            ]
        ),
        row_group_size=1_000,
    )

    _write_records(
        "emoprompt_fronts",
        emo_front_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("dataset", pa.string()),
                ("step", pa.int32()),
                ("rank", pa.int32()),
                ("member_id", pa.int32()),
                ("prompt_id", pa.string()),
                ("crowding_distance", pa.float64()),
                ("source", pa.string()),
                ("survived", pa.bool_()),
                ("avg_performance", pa.float64()),
                ("is_final_front", pa.bool_()),
                ("final_front_order", pa.int32()),
                ("aggregation_policy_json", pa.string()),
                ("performance_json", pa.string()),
                ("metadata_json", pa.string()),
            ]
        ),
        row_group_size=500,
    )

    _write_records(
        "emoprompt_member_evals",
        emo_member_eval_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("dataset", pa.string()),
                ("member_id", pa.int32()),
                ("prompt_id", pa.string()),
                ("sample_id", pa.string()),
                ("prediction_json", pa.string()),
                ("parser_error", pa.string()),
                ("raw_response", pa.string()),
            ]
        ),
        row_group_size=10_000,
    )

    # Write Hugging Face Dataset Card README.md
    readme_text = render_dataset_card(repo_id=repo_id, stats=stats)
    (output_dir / "README.md").write_text(readme_text, encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    print(f"\nBuilt dataset in {output_dir} | Total size: {total_bytes / (1024 * 1024):.2f} MB")
    return stats


def verify_dataset(results_dir: Path, output_dir: Path) -> None:
    """Run exhaustive end-to-end verification of the generated HF dataset."""
    from datasets import load_dataset

    print("\n=== VERIFICATION SUITE ===")

    # 1. Load every config through Hugging Face `datasets.load_dataset`
    readme_text = (output_dir / "README.md").read_text(encoding="utf-8")
    fm = yaml.load(readme_text.split("---", 2)[1], Loader=YAML_LOADER)
    configs = [c["config_name"] for c in fm["configs"]]
    print(f"1. Loading all {len(configs)} configs via datasets.load_dataset() ...")
    for cfg in configs:
        ds_dict = load_dataset(str(output_dir), cfg)
        splits_summary = ", ".join(f"{k}={len(v):,}" for k, v in ds_dict.items())
        print(f"   OK  {cfg:24s} -> {splits_summary}")

    # 2. Check max cell size & max row group uncompressed size across ALL Parquets
    print("\n2. Checking Parquet viewer health (max cell size & max uncompressed row group) ...")
    max_cell_kb = 0.0
    max_cell_loc = ""
    max_rg_mb = 0.0
    max_rg_loc = ""
    for pq_path in sorted((output_dir / "data").rglob("*.parquet")):
        pf = pq.ParquetFile(pq_path)
        for rg_i in range(pf.metadata.num_row_groups):
            rg_mb = pf.metadata.row_group(rg_i).total_byte_size / (1024 * 1024)
            if rg_mb > max_rg_mb:
                max_rg_mb = rg_mb
                max_rg_loc = f"{pq_path.relative_to(output_dir)}[rg={rg_i}]"
        table = pq.read_table(pq_path)
        for field in table.schema:
            if pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                col = table.column(field.name)
                if col.null_count < len(col):
                    cmax = pc.max(pc.utf8_length(col)).as_py() / 1024.0
                    if cmax > max_cell_kb:
                        max_cell_kb = cmax
                        max_cell_loc = f"{pq_path.relative_to(output_dir)}.{field.name}"
    print(f"   Max single string cell : {max_cell_kb:.1f} KB ({max_cell_loc})")
    print(f"   Max uncompressed RG    : {max_rg_mb:.2f} MB ({max_rg_loc})")
    assert max_rg_mb < 200.0, f"Row group too large for HF Dataset Viewer: {max_rg_mb:.2f} MB"

    # 3. Privacy, secret, and upstream text leak audit across ALL output files
    print("\n3. Scanning ALL output Parquet string columns for private paths, secrets, and upstream text ...")
    forbidden_regexes = [
        ("jupyterhub_path", r"/jupyterhub/user/"),
        ("pdarshan", r"pdarshan"),
        ("tailscale", r"ts\.net"),
        ("localhost_proxy", r"localhost:20128"),
        ("local_proxy_stub", r"local-openai-compatible-proxy"),
        ("ag0_key_name", r'"api_key_name"\s*:\s*"AG0"'),
        ("fake_openai_deepseek", r"openai/deepseek-v4\.1-flash"),
        ("openai_sk", r"(^|[^A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),
        ("hf_token", r"(^|[^A-Za-z0-9])hf_[A-Za-z0-9]{20,}"),
        ("aws_key", r"AKIA[0-9A-Z]{16}"),
    ]

    # Collect distinctive snippets from upstream test/train/demo inputs (especially WildGuard & BRIGHTER)
    upstream_snippets: List[Tuple[str, str]] = []
    for ds in ("wildguard", "brighter", "help2steer", "aafaq"):
        ep = sorted(results_dir.glob(f"task-deepseek-optim-deepseek-run-1/textgrad/{ds}/evals/eval_prompt_id_*.parquet"))[0]
        df_ep = pd.read_parquet(ep, columns=["inputs"]).head(15)
        for inp in df_ep["inputs"]:
            for val in dict(inp).values():
                s = str(val).strip()
                if len(s) >= 60:
                    upstream_snippets.append((f"{ds}_test", s[:60]))
        sb = json.loads(
            pd.read_parquet(
                results_dir / f"task-deepseek-optim-deepseek-run-1/opro/{ds}/run_logs/step_0001.parquet",
                columns=["batch"],
            )["batch"].iloc[0]
        )
        for sample in sb["samples"][:10]:
            for val in sample["inputs"].values():
                s = str(val).strip()
                if len(s) >= 60:
                    upstream_snippets.append((f"{ds}_train", s[:60]))

    combined_upstream_re = "|".join(re.escape(sn) for _, sn in upstream_snippets)

    leak_hits: List[str] = []
    for pq_path in sorted((output_dir / "data").rglob("*.parquet")):
        table = pq.read_table(pq_path)
        for field in table.schema:
            if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                continue
            col = table.column(field.name)
            if col.null_count == len(col):
                continue
            for pname, pat_str in forbidden_regexes:
                if pc.any(pc.match_substring_regex(col, pat_str)).as_py():
                    leak_hits.append(f"FORBIDDEN({pname}) in {pq_path.relative_to(output_dir)}.{field.name}")
            if pc.any(pc.match_substring_regex(col, combined_upstream_re)).as_py():
                # Find the exact offending snippet
                mask = pc.match_substring_regex(col, combined_upstream_re)
                sample_val = pc.filter(col, mask)[0].as_py()
                matched_tag = next((f"{t}:{s[:40]!r}" for t, s in upstream_snippets if s in sample_val), "matched")
                leak_hits.append(
                    f"UPSTREAM_TEXT({matched_tag}) in {pq_path.relative_to(output_dir)}.{field.name}"
                )

    if leak_hits:
        raise AssertionError("Leak audit FAILED:\n  " + "\n  ".join(leak_hits))
    print(f"   PASS  0 private paths, 0 secrets, 0 upstream text leaks across {len(upstream_snippets)} checked snippets!")

    # 4. Exact metric parity check: recompute test accuracies from eval_* vs prompts.eval_metrics_json
    print("\n4. Verifying exact accuracy parity (recomputed from eval_* vs prompts.eval_metrics_json) ...")
    prompts_df = pd.read_parquet(output_dir / "data" / "prompts" / "train-00000-of-00001.parquet")
    max_diff = 0.0
    checked_pairs = 0
    for ds, tasks in DATASET_TASKS.items():
        ev_df = pd.read_parquet(output_dir / "data" / f"eval_{ds}" / "test-00000-of-00001.parquet")
        p_sub = prompts_df[prompts_df["dataset"] == ds].set_index(["run_id", "prompt_id"])
        for (rid, pid), grp in ev_df.groupby(["run_id", "prompt_id"], sort=False):
            expected_metrics = json.loads(p_sub.loc[(rid, pid), "eval_metrics_json"])
            for t in tasks:
                valid = grp[[f"gt_{t}", f"pred_{t}"]].dropna()
                recomputed = float((valid[f"gt_{t}"] == valid[f"pred_{t}"]).mean()) if len(valid) else None
                expected = expected_metrics[t]["accuracy"]["value"]
                if recomputed is not None and expected is not None:
                    diff = abs(recomputed - float(expected))
                    max_diff = max(max_diff, diff)
                    checked_pairs += 1
    assert max_diff < 1e-12, f"Metric parity mismatch: max_diff={max_diff}"
    print(f"   PASS  Checked {checked_pairs:,d} (run, prompt, task) accuracies; max abs diff = {max_diff:.2e}")

    # 5. Verify SHA-256 re-hydration against local expt/data/{AAFAQ,BRIGHTER,WildGuard} if present
    print("\n5. Verifying SHA-256 re-hydration against local expt/data (if present) ...")
    idx_test = pd.read_parquet(output_dir / "data" / "samples_index" / "test-00000-of-00001.parquet")
    local_checks = [
        ("aafaq", Path("expt/data/AAFAQ/AAFAQ-test.csv"), ["QuestionText"]),
        ("brighter", Path("expt/data/BRIGHTER/BRIGHTER-test.parquet"), ["text"]),
        ("wildguard", Path("expt/data/WildGuard/WildGuard-test.parquet"), ["prompt", "response"]),
    ]
    for ds, path, cols in local_checks:
        if not path.is_file():
            print(f"   SKIP  {ds}: {path} not present locally")
            continue
        src = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
        src_hashes = set(src.apply(lambda r: hash_inputs({c: r[c] for c in cols}), axis=1))
        sub = idx_test[idx_test["dataset"] == ds]
        matched = int(sub["inputs_sha256"].isin(src_hashes).sum())
        assert matched == len(sub), f"SHA-256 re-hydration mismatch for {ds}: {matched}/{len(sub)}"
        print(f"   PASS  {ds:10s}: {matched}/{len(sub)} test samples matched 1-to-1 via inputs_sha256")

    # 6. Verify verbatim prompt_yaml round-trips cleanly through YAML loader
    print("\n6. Verifying verbatim prompt_yaml round-trip (sample check) ...")
    for raw_yaml, expected_pid in zip(
        prompts_df["prompt_yaml"].iloc[::100], prompts_df["prompt_id"].iloc[::100]
    ):
        doc = yaml.load(raw_yaml, Loader=YAML_LOADER)
        assert doc["artifact"]["prompt_id"] == expected_pid
        assert expected_pid in doc["prompt"]["initial_instruction"]
    print("   PASS  All sampled prompt_yaml documents round-trip cleanly!")
    print("\nALL VERIFICATIONS PASSED.")


def push_to_hub(output_dir: Path, repo_id: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_large_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(output_dir),
    )
    print(f"\nUploaded dataset to https://huggingface.co/datasets/{repo_id}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build & verify MOOSe Hugging Face Parquet dataset.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hf_dataset"))
    parser.add_argument("--repo-id", type=str, default="adivekar/MOOSe-results")
    parser.add_argument("--no-verify", action="store_true", help="Skip automated verification suite")
    parser.add_argument("--verify-only", action="store_true", help="Only run verification on existing output_dir")
    parser.add_argument("--push", action="store_true", help="Upload built dataset to Hugging Face Hub")
    parser.add_argument("--private", action="store_true", help="Create repo as private when pushing")
    args = parser.parse_args(argv)

    if not args.verify_only:
        build_dataset(args.results_dir, args.output_dir, args.repo_id)
    if not args.no_verify:
        verify_dataset(args.results_dir, args.output_dir)
    if args.push:
        push_to_hub(args.output_dir, args.repo_id, private=args.private)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
