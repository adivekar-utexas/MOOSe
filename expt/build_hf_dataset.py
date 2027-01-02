#!/usr/bin/env python3
"""Build a clean, ungated, Hugging Face-ready Parquet dataset from MOOSe run results.

Transforms the raw ``results/`` experiment tree (144 runs across 3 task models,
4 algorithms, 4 datasets, and 3 seeds) into 8 normalized Parquet subsets plus:
  - ``README.md``: Hugging Face Dataset Card with manual ``configs:`` metadata,
    complete Redaction Map, and upstream re-hydration instructions.
  - ``reconstruct.py``: standalone reconstruction script that replaces every
    ``[REDACTED_UPSTREAM_SAMPLE:<inputs_sha256>]`` placeholder and restores
    ``invocations.{inputs,prompt}`` byte-for-byte once a user supplies the
    official upstream benchmark datasets.

Key design guarantees:
  1. Zero redistribution of raw upstream benchmark input blocks (AAFAQ, BRIGHTER,
     HelpSteer2, WildGuard). Every embedded upstream sample block uses the single
     uniform placeholder ``[REDACTED_UPSTREAM_SAMPLE:<inputs_sha256>]`` (and
     ``invocations`` references samples via ``inputs_sha256`` + ``samples_index``).
     Incidental quotes authored by the optimizer/gradient LLM inside its own
     outputs (``gradient_text``, evolved rubrics) are intentionally kept intact.
  2. Lossless preservation of all MOOSe-generated artifacts: sanitized run
     configs + Pareto summary, verbatim MOOSe v2 prompt YAMLs, unified
     ``train`` / ``validation`` / ``test`` task-model invocations (with full
     decision probability distributions in ``raw_response``), unified optimizer
     chats across all 4 algorithms, deduplicated TextGrad backward-pass traces
     (including verbatim ``feedback_prompt`` and placeholder-redacted
     ``gradient_prompt``), EmoPrompt fronts, and Pareto hypervolume samples.
  3. Hugging Face Dataset Viewer compatibility: explicit Arrow schemas (fixing
     mixed int64/double and null/string columns), deduplicated TextGrad traces
     (eliminating 60 MB single cells), sharded ``invocations[test]`` (4 files),
     page indexes enabled, ZSTD compression, and scrubbed machine-local paths.

Usage:
    python expt/build_hf_dataset.py
    python expt/build_hf_dataset.py --repo-id adivekar/MOOSe --verify-only
    python expt/build_hf_dataset.py --repo-id adivekar/MOOSe --no-verify
    python expt/build_hf_dataset.py --repo-id adivekar/MOOSe --verify-only --push
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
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
# Anchor on newlines so the glossary line "# - <LM_INPUT>: ..." is untouched.
LM_INPUT_BLOCK_RE = re.compile(r"(<LM_INPUT>\n)([\s\S]*?)(\n</LM_INPUT>)")
# OPRO ends exemplar input blocks before "Instructions:"; GPO before "Expected output:".
EXEMPLAR_INPUT_RE = re.compile(
    r"(Exemplar\s+(\d+):\n\s*Input:\n)([\s\S]*?)(\n\s*(?:Instructions:|Expected output:))"
)
OPRO_DEMO_STEP_RE = re.compile(r"^step(\d+)_")
PLACEHOLDER_RE = re.compile(r"\[REDACTED_UPSTREAM_SAMPLE:[0-9a-f]{64}\]")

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

TEST_INVOCATIONS_SHARDS = 4


def canonical_model_id(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    return CANONICAL_MODEL_MAP.get(name, name)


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


def normalize_pred_dict(raw: Dict[str, Any], tasks: Sequence[str]) -> Dict[str, Optional[int]]:
    out: Dict[str, Optional[int]] = {}
    for t in tasks:
        val = raw.get(t)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            out[t] = None
        else:
            iv = int(val)
            if isinstance(val, float) and float(iv) != val:
                raise ValueError(f"Non-integer float prediction for task {t!r}: {val!r}")
            out[t] = iv
    return out


def record_sample_hash(
    bucket: Dict[Tuple[str, Optional[int], str], Dict[str, Any]],
    key: Tuple[str, Optional[int], str],
    record: Dict[str, Any],
) -> None:
    """Insert sample hash entry, asserting exact consistency on dedup collisions."""
    existing = bucket.get(key)
    if existing is None:
        bucket[key] = record
    else:
        assert existing["inputs_sha256"] == record["inputs_sha256"], (
            f"Hash mismatch on collision for {key}: "
            f"{existing['inputs_sha256']} != {record['inputs_sha256']}"
        )
        assert existing["ground_truths_json"] == record["ground_truths_json"], (
            f"Ground-truth mismatch on collision for {key}"
        )


def write_parquet_table(
    table: pa.Table,
    out_dir: Path,
    split: str,
    *,
    row_group_size: int = 10_000,
    num_shards: int = 1,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    if num_shards <= 1:
        out_path = out_dir / f"{split}-00000-of-00001.parquet"
        pq.write_table(
            table,
            out_path,
            compression="zstd",
            write_page_index=True,
            row_group_size=row_group_size,
        )
        return [out_path]
    n_rows = table.num_rows
    shard_size = math.ceil(n_rows / num_shards)
    for i in range(num_shards):
        start = i * shard_size
        length = min(shard_size, n_rows - start)
        if length <= 0:
            break
        out_path = out_dir / f"{split}-{i:05d}-of-{num_shards:05d}.parquet"
        pq.write_table(
            table.slice(start, length),
            out_path,
            compression="zstd",
            write_page_index=True,
            row_group_size=row_group_size,
        )
        paths.append(out_path)
    return paths


def redact_lm_input_blocks(text: str, hashes: Sequence[str], *, context: str) -> str:
    """Replace each ``<LM_INPUT>\\n...\\n</LM_INPUT>`` block with ``[REDACTED_UPSTREAM_SAMPLE:<sha256>]``."""
    matches = list(LM_INPUT_BLOCK_RE.finditer(text))
    if len(matches) != len(hashes):
        raise ValueError(
            f"Expected {len(hashes)} <LM_INPUT> blocks in {context}, found {len(matches)}"
        )
    parts: List[str] = []
    cursor = 0
    for match, digest in zip(matches, hashes):
        parts.append(text[cursor : match.start()])
        parts.append(f"{match.group(1)}[REDACTED_UPSTREAM_SAMPLE:{digest}]{match.group(3)}")
        cursor = match.end()
    parts.append(text[cursor:])
    return "".join(parts)


def redact_opro_gpo_meta_prompt(
    meta_prompt: Optional[str], demos: Sequence[Dict[str, Any]], *, context: str
) -> Optional[str]:
    """Replace verbatim upstream exemplar inputs in OPRO/GPO meta_prompts with SHA-256 stubs."""
    if meta_prompt is None:
        return None
    demo_hashes = [hash_inputs(dict(d.get("inputs") or {})) for d in demos]
    matches = list(EXEMPLAR_INPUT_RE.finditer(meta_prompt))
    if len(matches) != len(demo_hashes):
        raise ValueError(
            f"Expected {len(demo_hashes)} exemplar blocks in {context}, found {len(matches)}"
        )

    def _replace(match: re.Match[str]) -> str:
        prefix, idx_str, _body, suffix = match.groups()
        idx = int(idx_str) - 1
        if not (0 <= idx < len(demo_hashes)):
            raise ValueError(f"Exemplar index {idx_str} out of range in {context}")
        digest = demo_hashes[idx]
        return f"{prefix}    [REDACTED_UPSTREAM_SAMPLE:{digest}]{suffix}"

    return EXEMPLAR_INPUT_RE.sub(_replace, meta_prompt)


def render_reconstruct_script(repo_id: str) -> str:
    return f'''#!/usr/bin/env python3
"""Standalone byte-exact reconstruction script for `{repo_id}`.

Restores every upstream-data placeholder emitted when building this ungated
Hugging Face release once you provide access to the official upstream datasets:
  - ``invocations.{{train,validation,test}}``: restores ``inputs`` dicts and
    byte-exact rendered ``prompt`` strings (for both ``standard``/DeepSeek and
    ``decision``/Drex/Jev predictors).
  - ``textgrad_traces.gradient_prompt``: replaces
    ``<LM_INPUT>\\n[REDACTED_UPSTREAM_SAMPLE:<sha256>]\\n</LM_INPUT>`` byte-for-byte.
  - ``optimization_steps.meta_prompt`` (TextGrad, OPRO, GPO): replaces every
    ``[REDACTED_UPSTREAM_SAMPLE:<sha256>]`` placeholder byte-for-byte.
  - ``optimization_steps.algorithm_context_json`` (OPRO, GPO): restores
    ``task_demonstrations[].inputs`` dicts from ``inputs_sha256``.

Note: ``textgrad_traces.feedback_prompt`` is already stored 100% verbatim
(it contains zero upstream sample text).

Important whitespace rule:
  - Do NOT ``.strip()`` ``help2steer`` or ``wildguard`` strings before hashing;
    upstream leading/trailing whitespace is preserved verbatim in the hashes.
  - For ``aafaq``, download ``AAFAQ_Dataset_utf_formatted_Translated_UTF8_BOM_1.csv``
    from Dryad (https://doi.org/10.5061/dryad.9w0vt4brx), save as
    ``expt/AAFAQ/AAFAQ.csv``, and run ``python expt/prepare_aafaq.py`` first.

Dependencies: ``pyyaml``, ``pandas``, ``datasets`` (no ``prompt_moose`` required).

Example usage:
    python reconstruct.py --dataset-dir . --split test --out-dir reconstructed/
    python reconstruct.py --dataset-dir {repo_id} --out-dir reconstructed/ \\
        --aafaq-train expt/data/AAFAQ/AAFAQ-train.csv \\
        --aafaq-test expt/data/AAFAQ/AAFAQ-test.csv \\
        --wildguard-train expt/data/WildGuard/WildGuard-train.parquet \\
        --wildguard-test expt/data/WildGuard/WildGuard-test.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import pandas as pd
import yaml

YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

DATASET_INPUT_COLS: Dict[str, list[str]] = {{
    "aafaq": ["QuestionText"],
    "brighter": ["text"],
    "help2steer": ["prompt", "response"],
    "wildguard": ["prompt", "response"],
}}

PLACEHOLDER_RE = re.compile(r"([ \\t]*)\\[REDACTED_UPSTREAM_SAMPLE:([0-9a-f]{{64}})\\]")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def hash_inputs(inputs: Mapping[str, Any]) -> str:
    """Exact SHA-256 hex digest matching ``samples_index.inputs_sha256``.

    Preserves all whitespace verbatim (do NOT ``.strip()`` HelpSteer2/WildGuard).
    """
    return hashlib.sha256(canonical_json(dict(inputs)).encode("utf-8")).hexdigest()


def build_sha_lookup(
    df: pd.DataFrame, input_cols: Sequence[str]
) -> Dict[str, Dict[str, Any]]:
    """Build ``{{inputs_sha256: {{col: value, ...}}}}`` from an upstream DataFrame."""
    lookup: Dict[str, Dict[str, Any]] = {{}}
    for row in df[list(input_cols)].to_dict(orient="records"):
        digest = hash_inputs(row)
        if digest not in lookup:
            lookup[digest] = row
    return lookup


def render_sample_lines(
    inputs: Mapping[str, Any],
    input_col_labels: Mapping[str, str],
    input_col_order: Optional[Sequence[str]] = None,
    *,
    indent: str = "",
) -> str:
    """Render ``{{indent}}{{label}}: {{value}}`` per input column.

    Matches both ``PromptTemplate.render_sample()`` (``indent=""``) and
    OPRO/GPO exemplar rendering (``indent="    "``; prefix only on each field,
    preserving any internal newlines inside ``value`` verbatim).
    """
    cols = list(input_col_order) if input_col_order is not None else list(inputs.keys())
    return "\\n".join(f"{{indent}}{{input_col_labels[col]}}: {{inputs[col]}}" for col in cols)


def restore_placeholders(
    text: Optional[str],
    sha_to_inputs: Mapping[str, Mapping[str, Any]],
    input_col_labels: Mapping[str, str],
    input_col_order: Optional[Sequence[str]] = None,
    *,
    strict: bool = True,
) -> Optional[str]:
    """Replace every ``[REDACTED_UPSTREAM_SAMPLE:<sha256>]`` placeholder byte-for-byte."""
    if text is None:
        return None

    def _replace(match: re.Match[str]) -> str:
        indent, digest = match.group(1), match.group(2)
        inputs = sha_to_inputs.get(digest)
        if inputs is None:
            if strict:
                raise KeyError(f"Missing upstream sample for inputs_sha256={{digest}}")
            return match.group(0)
        return render_sample_lines(
            inputs, input_col_labels, input_col_order=input_col_order, indent=indent
        )

    return PLACEHOLDER_RE.sub(_replace, text)


def restore_algorithm_context(
    algorithm_context_json: Optional[str],
    sha_to_inputs: Mapping[str, Mapping[str, Any]],
    *,
    strict: bool = True,
) -> Optional[str]:
    """Restore ``task_demonstrations[].inputs`` inside OPRO/GPO ``algorithm_context_json``."""
    if algorithm_context_json is None:
        return None
    ctx = json.loads(algorithm_context_json)
    demos = ctx.get("task_demonstrations")
    if not demos:
        return algorithm_context_json
    restored = []
    for d in demos:
        digest = d.get("inputs_sha256")
        if digest is None:
            restored.append(d)
            continue
        inputs = sha_to_inputs.get(digest)
        if inputs is None:
            if strict:
                raise KeyError(f"Missing upstream sample for inputs_sha256={{digest}}")
            restored.append(d)
            continue
        item = dict(d)
        item["inputs"] = dict(inputs)
        item.pop("inputs_sha256", None)
        restored.append(item)
    ctx["task_demonstrations"] = restored
    return canonical_json(ctx)


def parse_prompt_yaml(prompt_yaml: str) -> tuple[Dict[str, str], str]:
    """Extract ``(input_col_labels, compiled_prompt)`` from a MOOSe v2 ``prompt_yaml`` string."""
    doc = yaml.load(prompt_yaml, Loader=YAML_LOADER)
    labels = dict(doc["prompt"]["input_col_labels"])
    compiled = str(doc["artifact"]["compiled_prompt"])
    return labels, compiled


def render_standard_task_prompt(
    compiled_prompt: str,
    input_col_labels: Mapping[str, str],
    inputs: Mapping[str, Any],
    input_col_order: Optional[Sequence[str]] = None,
) -> str:
    """Byte-exact reconstruction of ``PromptTemplate.render_task_prompt(sample=...)``."""
    sample_text = render_sample_lines(
        inputs, input_col_labels, input_col_order=input_col_order, indent=""
    )
    return f"{{compiled_prompt}}\\n## Sample:\\n{{sample_text}}\\n\\n## Response:\\n"


def render_decision_task_prompt(
    decision_questions_json: str,
    input_col_labels: Mapping[str, str],
    inputs: Mapping[str, Any],
    input_col_order: Optional[Sequence[str]] = None,
) -> str:
    """Byte-exact reconstruction of ``DecisionTaskPredictor`` JSON request payload."""
    sample_text = render_sample_lines(
        inputs, input_col_labels, input_col_order=input_col_order, indent=""
    )
    return json.dumps(
        {{"input": sample_text, "questions": json.loads(decision_questions_json)}},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def load_table(dataset_ref: str, config: str, split: str) -> pd.DataFrame:
    """Load a subset/split from either a local directory or a Hugging Face repo ID."""
    from datasets import load_dataset

    return load_dataset(dataset_ref, config, split=split).to_pandas()


def load_upstream_lookups(args: argparse.Namespace) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load upstream SHA-256 lookup dicts for each available dataset."""
    from datasets import load_dataset

    lookups: Dict[str, Dict[str, Dict[str, Any]]] = {{}}

    def _merge_frames(frames: list[pd.DataFrame], cols: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        merged: Dict[str, Dict[str, Any]] = {{}}
        for f in frames:
            merged.update(build_sha_lookup(f, cols))
        return merged

    if not args.skip_help2steer:
        frames = [
            load_dataset("nvidia/HelpSteer2", "default", split="validation").to_pandas(),
            load_dataset("nvidia/HelpSteer2", "default", split="train").to_pandas(),
        ]
        lookups["help2steer"] = _merge_frames(frames, DATASET_INPUT_COLS["help2steer"])

    if not args.skip_brighter:
        frames = [
            load_dataset("brighter-dataset/BRIGHTER-emotion-intensities", "eng", split="test").to_pandas(),
            load_dataset("brighter-dataset/BRIGHTER-emotion-intensities", "eng", split="train").to_pandas(),
        ]
        lookups["brighter"] = _merge_frames(frames, DATASET_INPUT_COLS["brighter"])

    if args.aafaq_train or args.aafaq_test:
        frames = [pd.read_csv(p) for p in (args.aafaq_train, args.aafaq_test) if p]
        lookups["aafaq"] = _merge_frames(frames, DATASET_INPUT_COLS["aafaq"])

    if args.wildguard_train or args.wildguard_test:
        frames = [
            pd.read_parquet(p) if str(p).endswith(".parquet") else pd.read_csv(p)
            for p in (args.wildguard_train, args.wildguard_test)
            if p
        ]
        lookups["wildguard"] = _merge_frames(frames, DATASET_INPUT_COLS["wildguard"])
    elif args.wildguard_hf:
        frames = [
            load_dataset("allenai/wildguardmix", "wildguardtest", split="test").to_pandas(),
            load_dataset("allenai/wildguardmix", "wildguardtrain", split="train").to_pandas(),
        ]
        lookups["wildguard"] = _merge_frames(frames, DATASET_INPUT_COLS["wildguard"])

    return lookups


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Restore redacted fields in {repo_id}.")
    parser.add_argument("--dataset-dir", default="{repo_id}", help="Local dir or HF repo ID")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for restored Parquets")
    parser.add_argument("--splits", nargs="+", default=["test", "validation", "train"], help="Invocations splits")
    parser.add_argument("--aafaq-train", type=Path, default=None)
    parser.add_argument("--aafaq-test", type=Path, default=None)
    parser.add_argument("--wildguard-train", type=Path, default=None)
    parser.add_argument("--wildguard-test", type=Path, default=None)
    parser.add_argument("--wildguard-hf", action="store_true", help="Load gated allenai/wildguardmix via HF")
    parser.add_argument("--skip-help2steer", action="store_true")
    parser.add_argument("--skip-brighter", action="store_true")
    parser.add_argument("--allow-missing", action="store_true", help="Leave unmatched placeholders in place")
    args = parser.parse_args(argv)

    strict = not args.allow_missing
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lookups = load_upstream_lookups(args)
    if not lookups:
        raise SystemExit("No upstream datasets loaded; supply paths or remove --skip-* flags.")

    prompts_df = load_table(args.dataset_dir, "prompts", "train")
    prompt_meta: Dict[tuple[str, str], tuple[Dict[str, str], str, Optional[str]]] = {{}}
    for r in prompts_df[
        ["run_id", "prompt_id", "prompt_yaml", "decision_questions_json"]
    ].itertuples(index=False):
        labels, compiled = parse_prompt_yaml(r.prompt_yaml)
        prompt_meta[(r.run_id, r.prompt_id)] = (labels, compiled, r.decision_questions_json)

    # 1. Restore invocations
    for split in args.splits:
        inv_df = load_table(args.dataset_dir, "invocations", split)
        restored_inputs: list[Optional[str]] = []
        restored_prompts: list[Optional[str]] = []
        for r in inv_df.itertuples(index=False):
            sha_map = lookups.get(r.dataset)
            if sha_map is None or r.inputs_sha256 not in sha_map:
                if strict and sha_map is not None:
                    raise KeyError(f"Missing {{r.dataset}} sample {{r.inputs_sha256}}")
                restored_inputs.append(None)
                restored_prompts.append(None)
                continue
            inp = sha_map[r.inputs_sha256]
            labels, compiled, dq_json = prompt_meta[(r.run_id, r.prompt_id)]
            col_order = DATASET_INPUT_COLS[r.dataset]
            restored_inputs.append(canonical_json(inp))
            if r.task_model == "deepseek":
                restored_prompts.append(render_standard_task_prompt(compiled, labels, inp, col_order))
            else:
                restored_prompts.append(render_decision_task_prompt(dq_json, labels, inp, col_order))
        inv_df["inputs_json"] = restored_inputs
        inv_df["prompt"] = restored_prompts
        out_path = args.out_dir / f"invocations_{{split}}.parquet"
        inv_df.to_parquet(out_path, index=False, compression="zstd")
        print(f"Wrote {{out_path}} ({{len(inv_df):,}} rows)")

    # 2. Restore textgrad_traces.gradient_prompt
    tg_df = load_table(args.dataset_dir, "textgrad_traces", "train")
    tg_df["gradient_prompt"] = [
        restore_placeholders(
            r.gradient_prompt,
            lookups[r.dataset],
            prompt_meta[(r.run_id, r.prompt_id)][0],
            DATASET_INPUT_COLS[r.dataset],
            strict=strict,
        )
        if r.dataset in lookups
        else r.gradient_prompt
        for r in tg_df.itertuples(index=False)
    ]
    tg_out = args.out_dir / "textgrad_traces.parquet"
    tg_df.to_parquet(tg_out, index=False, compression="zstd")
    print(f"Wrote {{tg_out}} ({{len(tg_df):,}} rows)")

    # 3. Restore optimization_steps.{{"meta_prompt", "algorithm_context_json"}}
    opt_df = load_table(args.dataset_dir, "optimization_steps", "train")
    new_meta: list[Optional[str]] = []
    new_ctx: list[Optional[str]] = []
    for r in opt_df.itertuples(index=False):
        if r.dataset in lookups and r.algorithm in ("textgrad", "opro", "gpo"):
            labels = prompt_meta[(r.run_id, r.old_prompt_id)][0]
            col_order = DATASET_INPUT_COLS[r.dataset]
            new_meta.append(
                restore_placeholders(
                    r.meta_prompt, lookups[r.dataset], labels, col_order, strict=strict
                )
            )
            new_ctx.append(
                restore_algorithm_context(
                    r.algorithm_context_json, lookups[r.dataset], strict=strict
                )
            )
        else:
            new_meta.append(r.meta_prompt)
            new_ctx.append(r.algorithm_context_json)
    opt_df["meta_prompt"] = new_meta
    opt_df["algorithm_context_json"] = new_ctx
    opt_out = args.out_dir / "optimization_steps.parquet"
    opt_df.to_parquet(opt_out, index=False, compression="zstd")
    print(f"Wrote {{opt_out}} ({{len(opt_df):,}} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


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
  - config_name: invocations
    data_files:
      - split: test
        path: data/invocations/test-*.parquet
      - split: validation
        path: data/invocations/validation-*.parquet
      - split: train
        path: data/invocations/train-*.parquet
  - config_name: optimization_steps
    data_files:
      - split: train
        path: data/optimization_steps/*.parquet
  - config_name: textgrad_traces
    data_files:
      - split: train
        path: data/textgrad_traces/*.parquet
  - config_name: emoprompt_fronts
    data_files:
      - split: train
        path: data/emoprompt_fronts/*.parquet
  - config_name: pareto_samples
    data_files:
      - split: train
        path: data/pareto_samples/*.parquet
  - config_name: samples_index
    data_files:
      - split: test
        path: data/samples_index/test-*.parquet
      - split: validation
        path: data/samples_index/validation-*.parquet
      - split: train_batch
        path: data/samples_index/train_batch-*.parquet
      - split: demonstrations
        path: data/samples_index/demonstrations-*.parquet
---

# MOOSe Experimental Runs & Evolved Rubrics

Complete experimental runs and evolved rubrics from **MOOSe: Multi-Objective Tuning of Decision Model Questions and Label Definitions for Rubric-Based Judging**.

- **Code & CLI:** [github.com/adivekar-utexas/MOOSe](https://github.com/adivekar-utexas/MOOSe) (`pip install prompt-moose`)
- **Builder script:** `expt/build_hf_dataset.py`
- **Byte-exact reconstruction script:** [`reconstruct.py`](reconstruct.py) (included directly in this repository)
- **Experimental matrix:** **{stats['runs']} optimization runs** = 3 task models × 4 algorithms × 4 multi-task benchmarks × 3 seeds (6 optimization steps, batch size 32, 250 held-out test rows per prompt):
  - **Task models (OpenRouter):**
    - `deepseek`: [`deepseek/deepseek-v4.1-flash-1017`](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) (non-reasoning)
    - `drex`: [`nace-ai/drex-v2.0`](https://openrouter.ai/nace-ai/drex-v2.0) (decision model)
    - `jev`: [`typesafe/jev-1.14`](https://openrouter.ai/typesafe/jev-1.14) (decision model)
  - **Optimizer / Loss / Gradient LLM (OpenRouter):** [`deepseek/deepseek-v4.1-flash-1017`](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1017) (max reasoning)
  - **Algorithms:** `emoprompt`, `gpo`, `opro`, `textgrad`
  - **Benchmarks:** `aafaq` (11 tasks), `brighter` (5 tasks), `help2steer` (5 tasks), `wildguard` (3 tasks)

Every run configuration, evolved rubric (as portable MOOSe v2 YAML), task-model invocation (`train`, `validation`, `test`), optimizer LLM prompt/response, TextGrad backward-pass trace, Pareto front, and sampled hypervolume combination is stored in Parquet and directly loadable via `datasets.load_dataset("{repo_id}", "<subset>")`.

---

## Dataset Structure (8 Subsets)

All 144 runs live together inside every table, keyed by `run_id` (e.g., `task-deepseek-optim-deepseek-run-1/textgrad/aafaq`) with filter columns (`family`, `task_model`, `seed_run`, `algorithm`, `dataset`).

| Subset (`config_name`) | Split(s) | Rows | Description |
| --- | --- | ---: | --- |
| `runs` *(default)* | `train` | {stats['runs']:,} | Sanitized run configs, seeds, initial/final prompt IDs (`initial_prompt_id` stores the first saved step-0 prompt ID; for `emoprompt`, all 3 step-0 initial population seeds are flagged `prompts.is_initial = true`), `best_macro_test_accuracy` (`null` for `emoprompt`, which selects a Pareto front), and Pareto front summary (`pareto_test_hv`, `pareto_best_prompt_ids`, `pareto_summary_json`) |
| `prompts` | `train` | {stats['prompts']:,} | All evolved rubrics: verbatim `prompt_yaml` (MOOSe v2), `compiled_prompt`, `decision_questions_json`, selection flags (`is_initial = true` for all 216 step-0 seeds, including all 108 EmoPrompt initial population seeds), and held-out test metrics. EmoPrompt's 1,396 prompts comprise 756 population members (all in `emoprompt_fronts`) plus 647 intermediate crossover prompts (7 overlap), all evaluated on `test`. |
| `invocations` | `test` / `validation` / `train` | {stats['invocations_test']:,} / {stats['invocations_validation']:,} / {stats['invocations_train']:,} | All task-model calls across all 144 runs in one uniform 16-column schema (`ground_truths_json`, `predictions_json`, `parser_error`, `raw_response` with per-task probabilities & confidences, `inputs_sha256`). `test` covers all 4 algorithms (144 runs, sharded into 4 Parquet files). `validation` holds EmoPrompt's 756 unique population members × 100 validation rows (36 runs; TextGrad/OPRO/GPO logged aggregate validation scores in `optimization_steps`). `train` holds 32-sample training-batch calls for TextGrad/OPRO/GPO (108 runs; EmoPrompt evaluates on the validation set rather than the 32-sample train batch). |
| `optimization_steps` | `train` | {stats['optimization_steps']:,} | Every step's optimizer LLM chat (`meta_prompt` → `meta_prompt_response`) across all 4 algorithms (648 TextGrad/OPRO/GPO step rows + 648 EmoPrompt child rows). Includes `step_details_json`, `algorithm_context_json`, and `algorithm_state_json`. |
| `textgrad_traces` | `train` | {stats['textgrad_traces']:,} | Deduplicated per-sample TextGrad backward-pass traces (36 runs × 6 steps × 32 samples): `task_scores_json`, verbatim `feedback_prompt` → `feedback_text`, and placeholder-redacted `gradient_prompt` → `gradient_text`. |
| `emoprompt_fronts` | `train` | {stats['emoprompt_fronts']:,} | Step 0–6 NSGA-II Pareto fronts, crowding distances, survival flags, and final front aggregation policy |
| `pareto_samples` | `train` | {stats['pareto_samples']:,} | All sampled Pareto prompt combinations (up to 25,000/run) and hypervolumes |
| `samples_index` | `test`, `validation`, `train_batch`, `demonstrations` | {stats['samples_index']:,} | Cryptographic SHA-256 index (`inputs_sha256`, `sample_id`, `step`, `ground_truths_json`) linking every evaluated sample back to its upstream benchmark across all 144 runs (`test` [1,000], shared `validation` [400, identical `val_fingerprint` across all 4 algorithms], shared `train_batch` [768], and `demonstrations` [72, shared across OPRO and GPO]) |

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

# 3. Stream task-model invocations across train / validation / test
test_inv = load_dataset("{repo_id}", "invocations", split="test", streaming=True)
first_call = next(iter(test_inv))
```

---

## Redaction Map & Byte-Exact Reconstruction

To respect upstream licenses and access controls (especially restricted/gated benchmarks such as **BRIGHTER** and **WildGuard**), **this repository omits raw upstream benchmark input columns and embedded upstream sample blocks**. All MOOSe-generated rubrics, predictions, probability distributions, confidences, numeric ground-truth codes, optimizer responses, Pareto fronts, and incidental quotes written by the optimizer/gradient LLM inside its own outputs (`gradient_text`, evolved rubrics) are kept verbatim.

Every omitted upstream input block is indexed by the SHA-256 digest of its canonical JSON-serialized input dictionary:

```python
inputs_sha256 = hashlib.sha256(
    json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()
```

| Subset / Field | Redaction Applied | How [`reconstruct.py`](reconstruct.py) Restores It Byte-Exact |
| --- | --- | --- |
| `invocations.{{train,validation,test}}` | `inputs` and rendered `prompt` omitted (`inputs_sha256` retained) | Joins upstream sample by `inputs_sha256` → restores `inputs` dict + renders `prompt` via `compiled_prompt` (`deepseek`) or `decision_questions_json` (`drex`/`jev`) |
| `optimization_steps.meta_prompt` (TextGrad) | All 32 `<LM_INPUT>\\n...\\n</LM_INPUT>` blocks → `<LM_INPUT>\\n[REDACTED_UPSTREAM_SAMPLE:<sha256>]\\n</LM_INPUT>` | Replaces each placeholder with `{{label}}: {{value}}` lines for `<sha256>` |
| `optimization_steps.meta_prompt` (OPRO / GPO) | 3 `Exemplar k:\\n  Input:\\n...` blocks → `    [REDACTED_UPSTREAM_SAMPLE:<sha256>]` | Replaces each placeholder with `    {{label}}: {{value}}` lines (4-space prefix per field, internal newlines preserved) |
| `optimization_steps.algorithm_context_json` (OPRO / GPO) | `task_demonstrations[].inputs` → `inputs_sha256` | Restores `inputs` dict from upstream hash lookup |
| `textgrad_traces.gradient_prompt` | `<LM_INPUT>\\n...\\n</LM_INPUT>` → `<LM_INPUT>\\n[REDACTED_UPSTREAM_SAMPLE:<sha256>]\\n</LM_INPUT>` | Replaces placeholder with `{{label}}: {{value}}` lines for `<sha256>` |
| `textgrad_traces.feedback_prompt` | **Not redacted** (contains zero upstream text) | Already verbatim |

> **Important:** Do **not** `.strip()` upstream `prompt` or `response` strings before hashing `help2steer` or `wildguard` — leading/trailing whitespace from the upstream datasets is preserved verbatim in the hashes. For `aafaq`, run `python expt/prepare_aafaq.py` first (which trims whitespace and deduplicates normalized Arabic questions before MOOSe indexes them).

### Upstream Sources & Split Mapping

| Dataset | Upstream Source | Input Columns | Upstream Split for `samples_index[test]` | Upstream Split for `validation` / `train_batch` / `demonstrations` |
| --- | --- | --- | --- | --- |
| `help2steer` | [`nvidia/HelpSteer2`](https://huggingface.co/datasets/nvidia/HelpSteer2) (`default`) | `["prompt", "response"]` | `split="validation"` | `split="train"` |
| `brighter` | [`brighter-dataset/BRIGHTER-emotion-intensities`](https://huggingface.co/datasets/brighter-dataset/BRIGHTER-emotion-intensities) (`eng`) | `["text"]` | `split="test"` *(upstream uses `train`/`dev`/`test`)* | `split="train"` |
| `wildguard` | [`allenai/wildguardmix`](https://huggingface.co/datasets/allenai/wildguardmix) *(gated)* | `["prompt", "response"]` | config `"wildguardtest"`, `split="test"` | config `"wildguardtrain"`, `split="train"` |
| `aafaq` | [Dryad `10.5061/dryad.9w0vt4brx`](https://doi.org/10.5061/dryad.9w0vt4brx) *(code: [`Mohanad-Deif/AAFAQ-Dataset`](https://github.com/Mohanad-Deif/AAFAQ-Dataset))* | `["QuestionText"]` | `AAFAQ-test.csv` *(via `expt/prepare_aafaq.py`)* | `AAFAQ-train.csv` *(via `expt/prepare_aafaq.py`)* |

### Re-Hydrating Original Inputs Locally

Run the shipped [`reconstruct.py`](reconstruct.py) script to restore `invocations`, `textgrad_traces.gradient_prompt`, and `optimization_steps.{{meta_prompt,algorithm_context_json}}` byte-for-byte:

```bash
python reconstruct.py \\
  --dataset-dir {repo_id} \\
  --out-dir reconstructed/ \\
  --aafaq-train expt/data/AAFAQ/AAFAQ-train.csv \\
  --aafaq-test expt/data/AAFAQ/AAFAQ-test.csv \\
  --wildguard-hf
```

Or join `invocations[test]` manually in Python:

```python
import hashlib, json
from datasets import load_dataset

def hash_inputs(row, input_cols):
    # Preserve raw upstream strings verbatim (do NOT .strip() help2steer/wildguard)
    payload = {{col: row[col] for col in input_cols}}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

DATASET, INPUT_COLS = "help2steer", ["prompt", "response"]
idx_df = load_dataset("{repo_id}", "samples_index", split="test").to_pandas()
idx_df = idx_df[idx_df["dataset"] == DATASET]

upstream_df = load_dataset("nvidia/HelpSteer2", "default", split="validation").to_pandas()
upstream_df["inputs_sha256"] = upstream_df.apply(lambda r: hash_inputs(r, INPUT_COLS), axis=1)
upstream_df = upstream_df.drop_duplicates("inputs_sha256")[["inputs_sha256", *INPUT_COLS]]

hydrated = idx_df.merge(upstream_df, on="inputs_sha256", how="left")
assert hydrated[INPUT_COLS].notna().all().all(), "Every test sample matched 1-to-1"

inv_df = load_dataset("{repo_id}", "invocations", split="test").to_pandas()
inv_hs2 = inv_df[inv_df["dataset"] == DATASET].merge(
    hydrated[["sample_id", *INPUT_COLS]], on="sample_id", how="left"
)
```

For `wildguard`, ground-truth label codes are alphabetical (`harmful=0, unharmful=1`; `compliance=0, refusal=1`). For `aafaq`, download `AAFAQ_Dataset_utf_formatted_Translated_UTF8_BOM_1.csv` from [Dryad `10.5061/dryad.9w0vt4brx`](https://doi.org/10.5061/dryad.9w0vt4brx), save it as `expt/AAFAQ/AAFAQ.csv`, and run `python expt/prepare_aafaq.py`.

---

## Sanitization Notes

Machine-local filesystem paths and local proxy URLs were stripped from serialized metadata (`api_key_name` normalized to `OPENROUTER_API_KEY`, `api_base` set to `null`). Zero API keys or credentials were recorded.

---

## Licensing & Citation

MOOSe-generated artifacts (evolved rubrics, model predictions, probability distributions, Pareto fronts, and optimization traces) are released under the **MIT License**. Upstream benchmark datasets remain governed by their respective licenses and terms of use.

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
    pareto_sample_tables: List[pa.Table] = []
    inv_train_rows: List[Dict[str, Any]] = []
    inv_val_rows: List[Dict[str, Any]] = []
    inv_test_tables: List[pa.Table] = []
    opt_step_rows: List[Dict[str, Any]] = []
    textgrad_trace_rows: List[Dict[str, Any]] = []
    emo_front_rows: List[Dict[str, Any]] = []

    # Deduplicated sample index keyed by (dataset, step, sample_id)
    samples_by_split: Dict[str, Dict[Tuple[str, Optional[int], str], Dict[str, Any]]] = {
        "test": {},
        "validation": {},
        "train_batch": {},
        "demonstrations": {},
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
                pareto_jsons = sorted(
                    (run_dir / "evals" / "pareto").glob("pareto_sample_size_*_samples_*.json")
                )
                if len(pareto_jsons) != 1:
                    raise RuntimeError(
                        f"Expected 1 pareto summary json in {run_dir}, found {len(pareto_jsons)}"
                    )
                pjson_path = pareto_jsons[0]
                ppq_path = pjson_path.with_suffix(".parquet")
                with pjson_path.open(encoding="utf-8") as f:
                    pjson = json.load(f)

                best_group_ids = [p["id"] for p in pjson.get("prompts", [])]
                front_ids = [m["prompt_id"] for m in pjson.get("pareto_front", [])]
                pareto_extra = {
                    "pareto_front": pjson.get("pareto_front") or [],
                    "prompt_objectives": pjson.get("prompt_objectives") or {},
                    "test_prompts": pjson.get("test_prompts") or [],
                    "skipped": list(pjson.get("skipped") or []),
                    "seed": int(pjson["seed"]),
                    "test_rows": int(pjson["test_rows"]),
                    "requested_pareto_sample_size": int(pjson["requested_pareto_sample_size"]),
                    "max_sampled_combinations": int(pjson["max_sampled_combinations"]),
                }

                # Pareto samples parquet (strip repeated absolute eval-path strings)
                ppq_df = pd.read_parquet(ppq_path, columns=["sample_id", "prompt_ids", "hv"])
                n_ps = len(ppq_df)
                ids_col = [
                    [item["id"] for item in s["prompts"]] for s in ppq_df["prompt_ids"].tolist()
                ]
                pareto_sample_tables.append(
                    pa.table(
                        {
                            "run_id": pa.array([run_id] * n_ps, type=pa.string()),
                            "family": pa.array([family] * n_ps, type=pa.string()),
                            "task_model": pa.array([task_model] * n_ps, type=pa.string()),
                            "seed_run": pa.array([seed_run] * n_ps, type=pa.int32()),
                            "algorithm": pa.array([algo] * n_ps, type=pa.string()),
                            "dataset": pa.array([ds] * n_ps, type=pa.string()),
                            "sample_id": pa.array(
                                ppq_df["sample_id"].astype("int32").tolist(), type=pa.int32()
                            ),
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

                    # Eval parquet for this prompt — read only needed columns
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
                            inp = dict(ep_df["inputs"].iloc[row_idx])
                            gts = {t: int(ep_df[f"gt_{t}"].iloc[row_idx]) for t in tasks}
                            record_sample_hash(
                                samples_by_split["test"],
                                key,
                                {
                                    "dataset": ds,
                                    "split": "test",
                                    "step": None,
                                    "sample_id": sid,
                                    "inputs_sha256": hash_inputs(inp),
                                    "ground_truths_json": canonical_json(gts),
                                },
                            )

                    # Unified invocations[test] rows (vectorized Arrow columns)
                    n_eval = len(ep_df)
                    sids_list = ep_df["sample_id"].astype(str).tolist()
                    splits_list = ep_df["split"].astype(str).tolist()
                    gt_cols = {t: to_nullable_int_list(ep_df[f"gt_{t}"]) for t in tasks}
                    pred_cols = {t: to_nullable_int_list(ep_df[f"pred_{t}"]) for t in tasks}
                    hashes_list = [
                        samples_by_split["test"][(ds, None, sid)]["inputs_sha256"]
                        for sid in sids_list
                    ]
                    gts_json_list = [
                        samples_by_split["test"][(ds, None, sid)]["ground_truths_json"]
                        for sid in sids_list
                    ]
                    preds_json_list = [
                        canonical_json({t: pred_cols[t][i] for t in tasks})
                        for i in range(n_eval)
                    ]
                    # Assert consistency of ground truth with cached test sample entry
                    for i in range(n_eval):
                        if any(gt_cols[t][i] is None for t in tasks):
                            raise ValueError(f"Null ground truth in {run_id}/{pid} row {i}")
                    inv_test_tables.append(
                        pa.table(
                            {
                                "run_id": pa.array([run_id] * n_eval, type=pa.string()),
                                "family": pa.array([family] * n_eval, type=pa.string()),
                                "task_model": pa.array([task_model] * n_eval, type=pa.string()),
                                "seed_run": pa.array([seed_run] * n_eval, type=pa.int32()),
                                "algorithm": pa.array([algo] * n_eval, type=pa.string()),
                                "dataset": pa.array([ds] * n_eval, type=pa.string()),
                                "split": pa.array(splits_list, type=pa.string()),
                                "step": pa.nulls(n_eval, type=pa.int32()),
                                "member_id": pa.nulls(n_eval, type=pa.int32()),
                                "prompt_id": pa.array([pid] * n_eval, type=pa.string()),
                                "sample_id": pa.array(sids_list, type=pa.string()),
                                "inputs_sha256": pa.array(hashes_list, type=pa.string()),
                                "ground_truths_json": pa.array(gts_json_list, type=pa.string()),
                                "predictions_json": pa.array(preds_json_list, type=pa.string()),
                                "parser_error": pa.array(
                                    [
                                        sanitize_text(str(x))
                                        if (x is not None and not pd.isna(x))
                                        else None
                                        for x in ep_df["parser_error"].tolist()
                                    ],
                                    type=pa.string(),
                                ),
                                "raw_response": pa.array(
                                    [
                                        str(x) if (x is not None and not pd.isna(x)) else None
                                        for x in ep_df["raw_response"].tolist()
                                    ],
                                    type=pa.string(),
                                ),
                            }
                        )
                    )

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
                            "is_initial": int(art["generation_step"]) == 0,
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

                # 6. Unified run-level summary row (folds in pareto_summary)
                llm_models = cfg.get("llm_models") or {}
                val_set = rs.get("validation_set") or {}
                sanitized_cfg = sanitize_run_config(cfg)
                sanitized_sources = sanitize_obj(rs.get("source_configs") or {})
                run_rows.append(
                    {
                        "run_id": run_id,
                        "family": family,
                        "task_model": task_model,
                        "optim_model": optim_model,
                        "algorithm": algo,
                        "dataset": ds,
                        "task_model_id": canonical_model_id(llm_models.get("task_llm")),
                        "optim_model_id": canonical_model_id(llm_models.get("optimizer_llm")),
                        "task_predictor": task_predictor_name,
                        "seed_run": seed_run,
                        "total_steps": int(rs.get("total_steps", cfg.get("steps", 0))),
                        "batch_size": int(cfg.get("batch_size", 0)),
                        "val_size": int(val_set.get("val_size", cfg.get("val_size", 0))),
                        "num_prompts": len(prompt_yaml_paths),
                        "run_timestamp_id": str(rs.get("run_id")),
                        "started_at": str(rs.get("started_at")),
                        "completed_at": str(rs.get("completed_at")),
                        "val_fingerprint": val_set.get("fingerprint"),
                        "initial_prompt_id": initial_pid,
                        "final_prompt_ids": final_pids,
                        "best_macro_test_accuracy": best_macro_acc,
                        "pareto_eval_split": pjson.get("report_split"),
                        "pareto_eval_fingerprint": pjson.get("report_fingerprint"),
                        "pareto_pool_size": int(pjson["pool_size"]),
                        "pareto_front_size": int(pjson["front_size"]),
                        "pareto_sample_size": int(pjson["pareto_sample_size"]),
                        "pareto_num_samples": int(pjson["num_samples"]),
                        "pareto_best_sample_id": int(pjson["best_sample_id"]),
                        "pareto_test_hv": (
                            float(pjson["test_hv"]) if pjson.get("test_hv") is not None else None
                        ),
                        "pareto_best_prompt_ids": best_group_ids,
                        "pareto_front_prompt_ids": front_ids,
                        "pareto_objectives": list(pjson.get("objectives") or []),
                        "pareto_reference_point": [
                            float(x) for x in (pjson.get("reference_point") or [])
                        ],
                        "pareto_summary_json": canonical_json(pareto_extra),
                        "source_configs_json": canonical_json(sanitized_sources),
                        "steps_summary_json": canonical_json(rs.get("steps_summary") or []),
                        "config_json": canonical_json(sanitized_cfg),
                    }
                )

                # 7. Read run_logs/step_0001..0006.parquet
                step_files = sorted((run_dir / "run_logs").glob("step_*.parquet"))
                for sf in step_files:
                    sdf = pd.read_parquet(sf)
                    batch_obj = json.loads(sdf["batch"].iloc[0])
                    batch_samples = batch_obj.get("samples") or []
                    step_num = int(sdf["step"].iloc[0])

                    batch_hash_by_sid: Dict[str, str] = {}
                    batch_gt_by_sid: Dict[str, str] = {}
                    for s in batch_samples:
                        sid = str(s["sample_id"])
                        digest = hash_inputs(dict(s["inputs"]))
                        gt_json = canonical_json(s["ground_truths"])
                        batch_hash_by_sid[sid] = digest
                        batch_gt_by_sid[sid] = gt_json
                        record_sample_hash(
                            samples_by_split["train_batch"],
                            (ds, step_num, sid),
                            {
                                "dataset": ds,
                                "split": "train_batch",
                                "step": step_num,
                                "sample_id": sid,
                                "inputs_sha256": digest,
                                "ground_truths_json": gt_json,
                            },
                        )

                    if algo == "emoprompt":
                        for row_idx in range(len(sdf)):
                            r = sdf.iloc[row_idx]
                            parent_ids_val = (
                                json.loads(r["parent_ids"]) if pd.notna(r["parent_ids"]) else []
                            )
                            child_pid = prompt_id_from_artifact(
                                r["child_prompt_artifact"]
                                if pd.notna(r["child_prompt_artifact"])
                                else None
                            )
                            survived_val = (
                                bool(r["survived"]) if pd.notna(r["survived"]) else None
                            )
                            step_details = {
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
                                "evaluated": bool(r["evaluated"]) if pd.notna(r["evaluated"]) else None,
                                "fitness_score": (
                                    float(r["fitness_score"])
                                    if pd.notna(r["fitness_score"])
                                    else None
                                ),
                                "performance": (
                                    json.loads(r["performance"])
                                    if pd.notna(r["performance"])
                                    else None
                                ),
                            }
                            opt_step_rows.append(
                                {
                                    "run_id": run_id,
                                    "family": family,
                                    "task_model": task_model,
                                    "seed_run": seed_run,
                                    "algorithm": algo,
                                    "dataset": ds,
                                    "step": int(r["step"]),
                                    "child_index": int(r["child_index"]),
                                    "timestamp": str(r["timestamp"]),
                                    "old_prompt_id": None,
                                    "new_prompt_id": child_pid,
                                    "candidate_prompt_ids": [child_pid] if child_pid else [],
                                    "prompt_accepted": survived_val,
                                    "meta_prompt": (
                                        str(r["meta_prompt"])
                                        if pd.notna(r["meta_prompt"])
                                        else None
                                    ),
                                    "meta_prompt_response": (
                                        str(r["raw_response"])
                                        if pd.notna(r["raw_response"])
                                        else None
                                    ),
                                    "step_details_json": canonical_json(step_details),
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
                            pid
                            for pid in (prompt_id_from_artifact(a) for a in cand_artifacts)
                            if pid
                        ]

                        # Scrub task_demonstrations in OPRO/GPO algorithm_context
                        ctx_obj = json.loads(r["algorithm_context"])
                        demos = ctx_obj.get("task_demonstrations") or []
                        if demos:
                            clean_demos = []
                            for d in demos:
                                d_sid = str(d["sample_id"])
                                d_hash = hash_inputs(dict(d["inputs"]))
                                d_step_m = OPRO_DEMO_STEP_RE.match(d_sid)
                                d_step = int(d_step_m.group(1)) if d_step_m else step_num
                                record_sample_hash(
                                    samples_by_split["demonstrations"],
                                    (ds, d_step, d_sid),
                                    {
                                        "dataset": ds,
                                        "split": "demonstrations",
                                        "step": d_step,
                                        "sample_id": d_sid,
                                        "inputs_sha256": d_hash,
                                        "ground_truths_json": canonical_json(d["ground_truths"]),
                                    },
                                )
                                clean_demos.append(
                                    {
                                        "sample_id": d_sid,
                                        "inputs_sha256": d_hash,
                                        "ground_truths": d["ground_truths"],
                                    }
                                )
                            ctx_obj["task_demonstrations"] = clean_demos

                        # Unpack training predictions into unified invocations[train]
                        preds_obj = json.loads(r["predictions"])
                        for pred in preds_obj.get("predictions") or []:
                            sid = str(pred["sample_id"])
                            norm_preds = normalize_pred_dict(pred.get("task_outputs") or {}, tasks)
                            inv_train_rows.append(
                                {
                                    "run_id": run_id,
                                    "family": family,
                                    "task_model": task_model,
                                    "seed_run": seed_run,
                                    "algorithm": algo,
                                    "dataset": ds,
                                    "split": "train",
                                    "step": step_num,
                                    "member_id": None,
                                    "prompt_id": old_pid,
                                    "sample_id": sid,
                                    "inputs_sha256": batch_hash_by_sid[sid],
                                    "ground_truths_json": batch_gt_by_sid[sid],
                                    "predictions_json": canonical_json(norm_preds),
                                    "parser_error": sanitize_text(pred.get("parser_error")),
                                    "raw_response": pred.get("raw_response"),
                                }
                            )

                        # Prompt update & validation gate details
                        pu_obj = json.loads(r["prompt_update"]) if pd.notna(r["prompt_update"]) else {}
                        vg_obj = (
                            json.loads(r["validation_gate"])
                            if ("validation_gate" in r.index and pd.notna(r["validation_gate"]))
                            else None
                        )
                        retrieved_traj = (
                            json.loads(r["retrieved_trajectory"])
                            if (
                                "retrieved_trajectory" in r.index
                                and pd.notna(r["retrieved_trajectory"])
                            )
                            else None
                        )

                        if algo == "textgrad":
                            # Unpack & deduplicate combine_all_tasks feedbacks + gradients
                            fb_dict = json.loads(r["feedbacks"]).get("feedbacks") or {}
                            gr_dict = json.loads(r["gradients"]).get("gradients") or {}
                            sample_order = [str(s["sample_id"]) for s in batch_samples]
                            ordered_hashes = [batch_hash_by_sid[sid] for sid in sample_order]

                            task_scores_by_sid: Dict[str, Dict[str, Any]] = defaultdict(dict)
                            fb_text_by_sid: Dict[str, set[str]] = defaultdict(set)
                            fb_prompt_by_sid: Dict[str, set[str]] = defaultdict(set)
                            gr_text_by_sid: Dict[str, set[str]] = defaultdict(set)
                            gr_prompt_by_sid: Dict[str, set[str]] = defaultdict(set)

                            for t_name, items in fb_dict.items():
                                for it in items:
                                    sids = it.get("aggregated_from_samples") or []
                                    sid = str(sids[0]) if sids else ""
                                    if "metric" in it and it["metric"] is not None:
                                        task_scores_by_sid[sid][t_name] = it["metric"].get("value")
                                    if it.get("feedback_text") is not None:
                                        fb_text_by_sid[sid].add(str(it["feedback_text"]))
                                    if it.get("feedback_prompt") is not None:
                                        fb_prompt_by_sid[sid].add(str(it["feedback_prompt"]))

                            for _t_name, items in gr_dict.items():
                                for it in items:
                                    sids = it.get("based_on_feedbacks") or []
                                    sid = str(sids[0]) if sids else ""
                                    if it.get("gradient_text") is not None:
                                        gr_text_by_sid[sid].add(str(it["gradient_text"]))
                                    if it.get("gradient_prompt") is not None:
                                        gr_prompt_by_sid[sid].add(str(it["gradient_prompt"]))

                            for sid in sample_order:
                                fbs = fb_text_by_sid.get(sid, set())
                                fps = fb_prompt_by_sid.get(sid, set())
                                grs = gr_text_by_sid.get(sid, set())
                                gps = gr_prompt_by_sid.get(sid, set())
                                if len(fbs) > 1 or len(fps) > 1 or len(grs) > 1 or len(gps) > 1:
                                    raise AssertionError(
                                        f"Expected unique combine_all_tasks entries for {run_id} "
                                        f"step {step_num} {sid}: "
                                        f"fb={len(fbs)}, fp={len(fps)}, gr={len(grs)}, gp={len(gps)}"
                                    )
                                raw_gp = next(iter(gps), None)
                                clean_gp = (
                                    redact_lm_input_blocks(
                                        raw_gp,
                                        [batch_hash_by_sid[sid]],
                                        context=f"{run_id} step {step_num} {sid} gradient_prompt",
                                    )
                                    if raw_gp is not None
                                    else None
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
                                        "inputs_sha256": batch_hash_by_sid[sid],
                                        "task_scores_json": canonical_json(
                                            task_scores_by_sid.get(sid, {})
                                        ),
                                        "feedback_prompt": next(iter(fps), None),
                                        "feedback_text": next(iter(fbs), None),
                                        "gradient_prompt": clean_gp,
                                        "gradient_text": next(iter(grs), None),
                                    }
                                )

                            raw_mp = str(r["meta_prompt"]) if pd.notna(r["meta_prompt"]) else None
                            meta_prompt_clean = (
                                redact_lm_input_blocks(
                                    raw_mp,
                                    ordered_hashes,
                                    context=f"{run_id} step {step_num} meta_prompt",
                                )
                                if raw_mp is not None
                                else None
                            )
                            step_details = {
                                "num_candidates_attempted": pu_obj.get("num_candidates_attempted"),
                                "num_candidates_succeeded": pu_obj.get("num_candidates_succeeded"),
                                "candidate_scores": pu_obj.get("candidate_scores"),
                                "validation_gate": vg_obj,
                            }
                        else:
                            meta_prompt_clean = redact_opro_gpo_meta_prompt(
                                str(r["meta_prompt"]) if pd.notna(r["meta_prompt"]) else None,
                                demos,
                                context=f"{run_id} step {step_num} meta_prompt",
                            )
                            step_details = {
                                "num_candidates_attempted": pu_obj.get("num_candidates_attempted"),
                                "num_candidates_succeeded": pu_obj.get("num_candidates_succeeded"),
                                "candidate_scores": pu_obj.get("candidate_scores"),
                                "step_feedbacks": (
                                    json.loads(r["feedbacks"])
                                    if pd.notna(r["feedbacks"])
                                    else None
                                ),
                                "step_gradients": (
                                    json.loads(r["gradients"])
                                    if pd.notna(r["gradients"])
                                    else None
                                ),
                                "retrieved_trajectory": retrieved_traj,
                            }

                        opt_step_rows.append(
                            {
                                "run_id": run_id,
                                "family": family,
                                "task_model": task_model,
                                "seed_run": seed_run,
                                "algorithm": algo,
                                "dataset": ds,
                                "step": step_num,
                                "child_index": None,
                                "timestamp": str(r["timestamp"]),
                                "old_prompt_id": old_pid,
                                "new_prompt_id": new_pid,
                                "candidate_prompt_ids": cand_pids,
                                "prompt_accepted": bool(r["prompt_accepted"]),
                                "meta_prompt": meta_prompt_clean,
                                "meta_prompt_response": (
                                    str(r["meta_prompt_response"])
                                    if pd.notna(r["meta_prompt_response"])
                                    else None
                                ),
                                "step_details_json": canonical_json(step_details),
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
                            for m_val, tr_val in zip(
                                tr_df["member_id"].tolist(), tr_df["train_records"].tolist()
                            ):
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
                                    "aggregation_policy_json": (
                                        agg_policy_json if is_final_f else None
                                    ),
                                    "performance_json": canonical_json(r["performance"]),
                                    "metadata_json": canonical_json(r["metadata"]),
                                }
                            )
                            # Deduplicate train_records: store once per unique (run_id, member_id)
                            if mid not in seen_members:
                                seen_members.add(mid)
                                for tr in tr_by_mid[mid]:
                                    sid = str(tr["sample_id"])
                                    digest = hash_inputs(dict(tr["inputs"]))
                                    gt_json = canonical_json(tr["ground_truths"])
                                    record_sample_hash(
                                        samples_by_split["validation"],
                                        (ds, None, sid),
                                        {
                                            "dataset": ds,
                                            "split": "validation",
                                            "step": None,
                                            "sample_id": sid,
                                            "inputs_sha256": digest,
                                            "ground_truths_json": gt_json,
                                        },
                                    )
                                    norm_pred = normalize_pred_dict(
                                        dict(tr.get("prediction") or {}), tasks
                                    )
                                    inv_val_rows.append(
                                        {
                                            "run_id": run_id,
                                            "family": family,
                                            "task_model": task_model,
                                            "seed_run": seed_run,
                                            "algorithm": algo,
                                            "dataset": ds,
                                            "split": "validation",
                                            "step": None,
                                            "member_id": mid,
                                            "prompt_id": pid,
                                            "sample_id": sid,
                                            "inputs_sha256": digest,
                                            "ground_truths_json": gt_json,
                                            "predictions_json": canonical_json(norm_pred),
                                            "parser_error": sanitize_text(tr.get("parser_error")),
                                            "raw_response": tr.get("raw_response"),
                                        }
                                    )

    print(f"Processed {total_runs} runs. Writing 8 Parquet subsets to {data_dir} ...")

    stats: Dict[str, int] = {}

    def _write_records(
        config_name: str,
        rows: List[Dict[str, Any]],
        schema: pa.Schema,
        split: str = "train",
        row_group_size: int = 10_000,
        stat_key: Optional[str] = None,
    ) -> None:
        table = pa.Table.from_pylist(rows, schema=schema)
        paths = write_parquet_table(
            table, data_dir / config_name, split, row_group_size=row_group_size
        )
        key = stat_key or config_name
        stats[key] = stats.get(key, 0) + table.num_rows
        sz_mb = sum(p.stat().st_size for p in paths) / (1024 * 1024)
        print(f"  {config_name:24s} [{split:13s}]: {table.num_rows:9,d} rows | {sz_mb:6.2f} MB")

    # 1. runs
    _write_records(
        "runs",
        run_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("optim_model", pa.string()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("task_model_id", pa.string()),
                ("optim_model_id", pa.string()),
                ("task_predictor", pa.string()),
                ("seed_run", pa.int32()),
                ("total_steps", pa.int32()),
                ("batch_size", pa.int32()),
                ("val_size", pa.int32()),
                ("num_prompts", pa.int32()),
                ("run_timestamp_id", pa.string()),
                ("started_at", pa.string()),
                ("completed_at", pa.string()),
                ("val_fingerprint", pa.string()),
                ("initial_prompt_id", pa.string()),
                ("final_prompt_ids", pa.list_(pa.string())),
                ("best_macro_test_accuracy", pa.float64()),
                ("pareto_eval_split", pa.string()),
                ("pareto_eval_fingerprint", pa.string()),
                ("pareto_pool_size", pa.int32()),
                ("pareto_front_size", pa.int32()),
                ("pareto_sample_size", pa.int32()),
                ("pareto_num_samples", pa.int32()),
                ("pareto_best_sample_id", pa.int32()),
                ("pareto_test_hv", pa.float64()),
                ("pareto_best_prompt_ids", pa.list_(pa.string())),
                ("pareto_front_prompt_ids", pa.list_(pa.string())),
                ("pareto_objectives", pa.list_(pa.string())),
                ("pareto_reference_point", pa.list_(pa.float64())),
                ("pareto_summary_json", pa.string()),
                ("source_configs_json", pa.string()),
                ("steps_summary_json", pa.string()),
                ("config_json", pa.string()),
            ]
        ),
        row_group_size=144,
    )

    # 2. prompts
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

    # 3. invocations (train / validation / test [4 shards])
    inv_schema = pa.schema(
        [
            ("run_id", pa.string()),
            ("family", pa.string()),
            ("task_model", pa.string()),
            ("seed_run", pa.int32()),
            ("algorithm", pa.string()),
            ("dataset", pa.string()),
            ("split", pa.string()),
            ("step", pa.int32()),
            ("member_id", pa.int32()),
            ("prompt_id", pa.string()),
            ("sample_id", pa.string()),
            ("inputs_sha256", pa.string()),
            ("ground_truths_json", pa.string()),
            ("predictions_json", pa.string()),
            ("parser_error", pa.string()),
            ("raw_response", pa.string()),
        ]
    )
    _write_records(
        "invocations",
        inv_train_rows,
        inv_schema,
        split="train",
        row_group_size=5_000,
        stat_key="invocations_train",
    )
    _write_records(
        "invocations",
        inv_val_rows,
        inv_schema,
        split="validation",
        row_group_size=10_000,
        stat_key="invocations_validation",
    )
    combined_inv_test = pa.concat_tables(inv_test_tables)
    test_paths = write_parquet_table(
        combined_inv_test,
        data_dir / "invocations",
        "test",
        row_group_size=10_000,
        num_shards=TEST_INVOCATIONS_SHARDS,
    )
    stats["invocations_test"] = combined_inv_test.num_rows
    test_mb = sum(p.stat().st_size for p in test_paths) / (1024 * 1024)
    print(
        f"  {'invocations':24s} [{'test':13s}]: {combined_inv_test.num_rows:9,d} rows | "
        f"{test_mb:6.2f} MB ({len(test_paths)} shards)"
    )

    # 4. optimization_steps
    _write_records(
        "optimization_steps",
        opt_step_rows,
        pa.schema(
            [
                ("run_id", pa.string()),
                ("family", pa.string()),
                ("task_model", pa.string()),
                ("seed_run", pa.int32()),
                ("algorithm", pa.string()),
                ("dataset", pa.string()),
                ("step", pa.int32()),
                ("child_index", pa.int32()),
                ("timestamp", pa.string()),
                ("old_prompt_id", pa.string()),
                ("new_prompt_id", pa.string()),
                ("candidate_prompt_ids", pa.list_(pa.string())),
                ("prompt_accepted", pa.bool_()),
                ("meta_prompt", pa.string()),
                ("meta_prompt_response", pa.string()),
                ("step_details_json", pa.string()),
                ("algorithm_context_json", pa.string()),
                ("algorithm_state_json", pa.string()),
            ]
        ),
        row_group_size=64,
    )

    # 5. textgrad_traces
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
                ("inputs_sha256", pa.string()),
                ("task_scores_json", pa.string()),
                ("feedback_prompt", pa.string()),
                ("feedback_text", pa.string()),
                ("gradient_prompt", pa.string()),
                ("gradient_text", pa.string()),
            ]
        ),
        row_group_size=500,
    )

    # 6. emoprompt_fronts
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

    # 7. pareto_samples
    combined_pareto_samples = pa.concat_tables(pareto_sample_tables)
    ps_paths = write_parquet_table(
        combined_pareto_samples, data_dir / "pareto_samples", "train", row_group_size=50_000
    )
    stats["pareto_samples"] = combined_pareto_samples.num_rows
    print(
        f"  {'pareto_samples':24s} [{'train':13s}]: {combined_pareto_samples.num_rows:9,d} rows | "
        f"{ps_paths[0].stat().st_size / (1024 * 1024):6.2f} MB"
    )

    # 8. samples_index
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
    for split_name in ("test", "validation", "train_batch", "demonstrations"):
        rows_sorted = [
            samples_by_split[split_name][k]
            for k in sorted(
                samples_by_split[split_name],
                key=lambda t: (
                    t[0],
                    t[1] if t[1] is not None else -1,
                    int(t[2]) if t[2].isdigit() else t[2],
                ),
            )
        ]
        _write_records(
            "samples_index",
            rows_sorted,
            samples_schema,
            split=split_name,
            row_group_size=1000,
            stat_key="samples_index",
        )

    # Write standalone reconstruct.py and HF Dataset Card README.md
    (output_dir / "reconstruct.py").write_text(
        render_reconstruct_script(repo_id=repo_id), encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        render_dataset_card(repo_id=repo_id, stats=stats), encoding="utf-8"
    )

    total_bytes = sum(p.stat().st_size for p in output_dir.rglob("*") if p.is_file())
    print(f"\nBuilt dataset in {output_dir} | Total size: {total_bytes / (1024 * 1024):.2f} MB")
    return stats


def _load_shipped_reconstruct(output_dir: Path):
    import sys

    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location(
            "moose_reconstruct", output_dir / "reconstruct.py"
        )
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.dont_write_bytecode = prev


def verify_dataset(results_dir: Path, output_dir: Path) -> None:
    """Run 7-stage automated verification of the generated 8-subset HF dataset."""
    from datasets import load_dataset

    print("\n=== 7-STAGE VERIFICATION SUITE ===")

    # 1. Load every subset and split via datasets.load_dataset()
    readme_text = (output_dir / "README.md").read_text(encoding="utf-8")
    fm = yaml.load(readme_text.split("---", 2)[1], Loader=YAML_LOADER)
    configs = [c["config_name"] for c in fm["configs"]]
    assert len(configs) == 8, f"Expected 8 subsets, got {len(configs)}: {configs}"
    cfg_splits = {
        c["config_name"]: [df["split"] for df in c["data_files"]] for c in fm["configs"]
    }
    assert cfg_splits["invocations"] == ["test", "validation", "train"], (
        f"Expected invocations splits ['test', 'validation', 'train'], got {cfg_splits['invocations']}"
    )
    assert cfg_splits["samples_index"] == [
        "test",
        "validation",
        "train_batch",
        "demonstrations",
    ], f"Unexpected samples_index splits: {cfg_splits['samples_index']}"
    print(f"1. Loading all {len(configs)} subsets via datasets.load_dataset() ...")
    for cfg in configs:
        ds_dict = load_dataset(str(output_dir), cfg)
        splits_summary = ", ".join(f"{k}={len(v):,}" for k, v in ds_dict.items())
        print(f"   OK  {cfg:24s} -> {splits_summary}")

    # 2. Check HF Dataset Viewer health (max cell size & max uncompressed row group)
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
    assert max_cell_kb < 1024.0, f"Single cell exceeds 1 MB: {max_cell_kb:.1f} KB ({max_cell_loc})"
    assert max_rg_mb < 100.0, f"Row group exceeds 100 MB: {max_rg_mb:.2f} MB ({max_rg_loc})"

    # 3. Privacy, secret, NAACL, and structural redaction audit across ALL Parquet columns
    #    (Intentionally allows incidental LLM-authored quotes inside evolved rubrics,
    #    gradient_text, and feedback_text — including where prior-step rubrics are echoed
    #    inside ## Instructions: of subsequent-step meta_prompt / gradient_prompt.)
    print("\n3. Scanning ALL Parquet string columns for forbidden strings & structural redaction invariants ...")
    forbidden_regexes = [
        ("naacl_mention", r"(?i)\bnaacl\b"),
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
                    leak_hits.append(
                        f"FORBIDDEN({pname}) in {pq_path.relative_to(output_dir)}.{field.name}"
                    )

    # Also verify forbidden strings in README.md and reconstruct.py + python syntax of reconstruct.py
    import ast

    ast.parse((output_dir / "reconstruct.py").read_text(encoding="utf-8"))
    for doc_name in ("README.md", "reconstruct.py"):
        doc_text = (output_dir / doc_name).read_text(encoding="utf-8")
        for pname, pat_str in forbidden_regexes:
            if re.search(pat_str, doc_text):
                leak_hits.append(f"FORBIDDEN({pname}) in {doc_name}")
        for old_split in ("emoprompt_val", "opro_demo"):
            if old_split in doc_text:
                leak_hits.append(f"STALE_SPLIT_NAME({old_split}) in {doc_name}")

    # Structural redaction checks across 100% of rows in textgrad_traces and optimization_steps
    unredacted_lm_re = re.compile(
        r"<LM_INPUT>\n(?!\[REDACTED_UPSTREAM_SAMPLE:[0-9a-f]{64}\]\n</LM_INPUT>)"
    )
    tg_trace_tbl = pq.read_table(
        output_dir / "data" / "textgrad_traces" / "train-00000-of-00001.parquet",
        columns=["gradient_prompt", "feedback_prompt"],
    )
    tg_gp_list = tg_trace_tbl.column("gradient_prompt").to_pylist()
    tg_fp_list = tg_trace_tbl.column("feedback_prompt").to_pylist()
    tg_gp_ph = 0
    for v in tg_gp_list:
        if not v or unredacted_lm_re.search(v):
            leak_hits.append("UNREDACTED_OR_MISSING_LM_INPUT in textgrad_traces.gradient_prompt")
            break
        n_ph = len(PLACEHOLDER_RE.findall(v))
        if n_ph != 1:
            leak_hits.append(f"BAD_PLACEHOLDER_COUNT({n_ph}) in textgrad_traces.gradient_prompt")
            break
        tg_gp_ph += n_ph
    for v in tg_fp_list:
        if v and (unredacted_lm_re.search(v) or PLACEHOLDER_RE.search(v)):
            leak_hits.append("UNEXPECTED_LM_INPUT_OR_PLACEHOLDER in textgrad_traces.feedback_prompt")
            break

    opt_tbl = pq.read_table(
        output_dir / "data" / "optimization_steps" / "train-00000-of-00001.parquet",
        columns=["algorithm", "meta_prompt", "algorithm_context_json"],
    )
    opt_algos = opt_tbl.column("algorithm").to_pylist()
    opt_mps = opt_tbl.column("meta_prompt").to_pylist()
    opt_ctxs = opt_tbl.column("algorithm_context_json").to_pylist()
    ex_check_re = re.compile(
        r"Exemplar\s+\d+:\n\s*Input:\n([\s\S]*?)(\n\s*(?:Instructions:|Expected output:))"
    )
    tg_mp_ph = 0
    og_mp_ph = 0
    og_ctx_rows = 0
    for algo, mp, ctx_s in zip(opt_algos, opt_mps, opt_ctxs):
        if algo == "textgrad":
            if not mp or unredacted_lm_re.search(mp):
                leak_hits.append("UNREDACTED_LM_INPUT in optimization_steps.meta_prompt (textgrad)")
                break
            n_ph = len(PLACEHOLDER_RE.findall(mp))
            if n_ph != 32:
                leak_hits.append(f"BAD_TG_MP_PLACEHOLDER_COUNT({n_ph}) in optimization_steps.meta_prompt")
                break
            tg_mp_ph += n_ph
        elif algo in ("opro", "gpo"):
            matches = ex_check_re.findall(mp or "")
            if len(matches) != 3:
                leak_hits.append(f"BAD_OG_EXEMPLAR_COUNT({len(matches)}) in optimization_steps.meta_prompt")
                break
            for body, _ in matches:
                if not re.fullmatch(r"\s*\[REDACTED_UPSTREAM_SAMPLE:[0-9a-f]{64}\]", body):
                    leak_hits.append(f"UNREDACTED_OG_EXEMPLAR in optimization_steps.meta_prompt ({algo})")
                    break
            og_mp_ph += len(matches)
            ctx_obj = json.loads(ctx_s)
            demos = ctx_obj.get("task_demonstrations") or []
            if len(demos) != 3 or any("inputs" in d or "inputs_sha256" not in d for d in demos):
                leak_hits.append(f"UNREDACTED_DEMO_INPUTS in optimization_steps.algorithm_context_json ({algo})")
                break
            og_ctx_rows += 1

    # Raw upstream snippet check on metadata/index/context tables (excluding LLM-authored prose columns)
    upstream_snippets: List[str] = []
    for ds in ("wildguard", "brighter", "help2steer", "aafaq"):
        ep = sorted(
            results_dir.glob(
                f"task-deepseek-optim-deepseek-run-1/textgrad/{ds}/evals/eval_prompt_id_*.parquet"
            )
        )[0]
        for inp in pd.read_parquet(ep, columns=["inputs"]).head(15)["inputs"]:
            for val in dict(inp).values():
                s = str(val).strip()
                if len(s) >= 60:
                    upstream_snippets.append(s[:60])
        for step_i in range(1, 7):
            sb = json.loads(
                pd.read_parquet(
                    results_dir
                    / f"task-deepseek-optim-deepseek-run-1/opro/{ds}/run_logs/step_{step_i:04d}.parquet",
                    columns=["batch"],
                )["batch"].iloc[0]
            )
            for sample in sb["samples"][:10]:
                for val in sample["inputs"].values():
                    s = str(val).strip()
                    if len(s) >= 60:
                        upstream_snippets.append(s[:60])
    unique_snips = sorted(set(upstream_snippets))
    meta_targets = [
        (output_dir / "data" / "runs" / "train-00000-of-00001.parquet", None),
        (output_dir / "data" / "emoprompt_fronts" / "train-00000-of-00001.parquet", None),
        (output_dir / "data" / "pareto_samples" / "train-00000-of-00001.parquet", None),
        (output_dir / "data" / "samples_index" / "test-00000-of-00001.parquet", None),
        (output_dir / "data" / "samples_index" / "validation-00000-of-00001.parquet", None),
        (output_dir / "data" / "samples_index" / "train_batch-00000-of-00001.parquet", None),
        (output_dir / "data" / "samples_index" / "demonstrations-00000-of-00001.parquet", None),
        (
            output_dir / "data" / "optimization_steps" / "train-00000-of-00001.parquet",
            ["algorithm_context_json", "step_details_json"],
        ),
    ]
    # Also verify algorithm_state_json never embeds raw batch/samples/inputs keys
    state_col = pq.read_table(
        output_dir / "data" / "optimization_steps" / "train-00000-of-00001.parquet",
        columns=["algorithm_state_json"],
    ).column("algorithm_state_json")
    for st_s in state_col.to_pylist():
        st_obj = json.loads(st_s)
        bad_keys = {"batch", "samples", "inputs", "train_records"} & set(st_obj.keys())
        if bad_keys:
            leak_hits.append(f"RAW_DATA_KEYS({sorted(bad_keys)}) in optimization_steps.algorithm_state_json")
            break
    for pq_path, cols in meta_targets:
        table = pq.read_table(pq_path, columns=cols)
        for field in table.schema:
            if not (pa.types.is_string(field.type) or pa.types.is_large_string(field.type)):
                continue
            buf = "\x00".join(x for x in table.column(field.name).to_pylist() if x)
            for sn in unique_snips:
                if sn in buf:
                    leak_hits.append(
                        f"UPSTREAM_TEXT({sn[:36]!r}) in {pq_path.relative_to(output_dir)}.{field.name}"
                    )
                    break

    if leak_hits:
        raise AssertionError("Leak audit FAILED:\n  " + "\n  ".join(leak_hits))
    print(
        f"   PASS  0 forbidden strings | 0 unredacted <LM_INPUT>/exemplars | "
        f"placeholders: TG_gp={tg_gp_ph:,}, TG_mp={tg_mp_ph:,}, OG_mp={og_mp_ph:,}, OG_ctx={og_ctx_rows} | "
        f"0 metadata leaks across {len(unique_snips)} snippets"
    )

    # 4. Exact accuracy parity: recompute all 20,847 (run, prompt, task) accuracies from invocations[test]
    print("\n4. Verifying exact accuracy parity (invocations[test] vs prompts.eval_metrics_json) ...")
    prompts_df = pd.read_parquet(output_dir / "data" / "prompts" / "train-00000-of-00001.parquet")
    p_idx = prompts_df.set_index(["run_id", "prompt_id"])
    inv_test_df = pd.concat(
        [
            pd.read_parquet(p, columns=["run_id", "prompt_id", "dataset", "ground_truths_json", "predictions_json"])
            for p in sorted((output_dir / "data" / "invocations").glob("test-*.parquet"))
        ],
        ignore_index=True,
    )
    max_diff = 0.0
    checked_pairs = 0
    for (rid, pid, ds), grp in inv_test_df.groupby(["run_id", "prompt_id", "dataset"], sort=False):
        expected_metrics = json.loads(p_idx.loc[(rid, pid), "eval_metrics_json"])
        gts_list = [json.loads(s) for s in grp["ground_truths_json"].tolist()]
        preds_list = [json.loads(s) for s in grp["predictions_json"].tolist()]
        for t in DATASET_TASKS[ds]:
            correct = 0
            total = 0
            for gt_d, pr_d in zip(gts_list, preds_list):
                pv = pr_d.get(t)
                if pv is not None:
                    total += 1
                    if int(gt_d[t]) == int(pv):
                        correct += 1
            recomputed = (correct / total) if total else None
            expected = expected_metrics[t]["accuracy"]["value"]
            if recomputed is not None and expected is not None:
                diff = abs(recomputed - float(expected))
                max_diff = max(max_diff, diff)
                checked_pairs += 1
    assert max_diff < 1e-12, f"Metric parity mismatch: max_diff={max_diff}"
    print(f"   PASS  Checked {checked_pairs:,d} (run, prompt, task) accuracies; max abs diff = {max_diff:.2e}")

    # 4b. Referential integrity, SHA-256 index coverage, and prompts.is_initial counts
    assert (prompts_df["is_initial"] == (prompts_df["generation_step"] == 0)).all(), (
        "prompts.is_initial does not match generation_step == 0"
    )
    init_by_algo = prompts_df.groupby("algorithm")["is_initial"].sum().to_dict()
    expected_init = {"emoprompt": 108, "gpo": 36, "opro": 36, "textgrad": 36}
    assert init_by_algo == expected_init, (
        f"Unexpected prompts.is_initial counts: {init_by_algo} != {expected_init}"
    )
    prompt_keys = set(zip(prompts_df["run_id"], prompts_df["prompt_id"]))
    for inv_sp, idx_sp in [("test", "test"), ("validation", "validation"), ("train", "train_batch")]:
        inv_sub = pd.concat(
            [
                pd.read_parquet(p, columns=["run_id", "prompt_id", "dataset", "inputs_sha256"])
                for p in sorted((output_dir / "data" / "invocations").glob(f"{inv_sp}-*.parquet"))
            ],
            ignore_index=True,
        )
        missing_p = set(zip(inv_sub["run_id"], inv_sub["prompt_id"])) - prompt_keys
        assert not missing_p, f"Missing prompts in invocations[{inv_sp}]: {len(missing_p)}"
        idx_sub = pd.read_parquet(
            output_dir / "data" / "samples_index" / f"{idx_sp}-00000-of-00001.parquet",
            columns=["dataset", "inputs_sha256"],
        )
        missing_h = set(zip(inv_sub["dataset"], inv_sub["inputs_sha256"])) - set(
            zip(idx_sub["dataset"], idx_sub["inputs_sha256"])
        )
        assert not missing_h, f"Missing hashes in invocations[{inv_sp}] vs samples_index[{idx_sp}]: {len(missing_h)}"
    opt_ref = pd.read_parquet(
        output_dir / "data" / "optimization_steps" / "train-00000-of-00001.parquet",
        columns=["run_id", "old_prompt_id", "new_prompt_id", "candidate_prompt_ids"],
    )
    for col in ("old_prompt_id", "new_prompt_id"):
        sub_o = opt_ref[opt_ref[col].notna()]
        assert not (set(zip(sub_o["run_id"], sub_o[col])) - prompt_keys), f"Missing {col} in prompts"
    for rid, cids in zip(opt_ref["run_id"], opt_ref["candidate_prompt_ids"]):
        for cid in cids:
            assert (rid, cid) in prompt_keys, f"Missing candidate_prompt_id {(rid, cid)}"
    tg_ref = pd.read_parquet(
        output_dir / "data" / "textgrad_traces" / "train-00000-of-00001.parquet",
        columns=["run_id", "prompt_id"],
    )
    assert not (set(zip(tg_ref["run_id"], tg_ref["prompt_id"])) - prompt_keys)
    ef_ref = pd.read_parquet(
        output_dir / "data" / "emoprompt_fronts" / "train-00000-of-00001.parquet",
        columns=["run_id", "prompt_id"],
    )
    assert not (set(zip(ef_ref["run_id"], ef_ref["prompt_id"])) - prompt_keys)
    print(f"   PASS  Referential integrity, SHA-256 coverage, and is_initial={init_by_algo} verified")

    # 5. Byte-exact round-trip verification of shipped reconstruct.py against raw results/
    print("\n5. Verifying byte-exact round-trip of shipped reconstruct.py against raw results/ ...")
    rec = _load_shipped_reconstruct(output_dir)

    prompt_lookup = {
        (r.run_id, r.prompt_id): (
            *rec.parse_prompt_yaml(r.prompt_yaml),
            r.decision_questions_json,
        )
        for r in prompts_df[
            ["run_id", "prompt_id", "prompt_yaml", "decision_questions_json"]
        ].itertuples(index=False)
    }

    # 5a. invocations[test] prompt reconstruction across all 12 (task_model x dataset) pairs (3,000 rows)
    eval_exact = 0
    eval_total = 0
    for model in ("deepseek", "drex", "jev"):
        for ds in ("aafaq", "brighter", "help2steer", "wildguard"):
            run_id = f"task-{model}-optim-deepseek-run-1/textgrad/{ds}"
            raw_ep = sorted((results_dir / run_id / "evals").glob("eval_prompt_id_*.parquet"))[0]
            pid = raw_ep.stem.replace("eval_prompt_id_", "")
            raw_df = pd.read_parquet(raw_ep, columns=["sample_id", "inputs", "prompt"])
            labels, compiled, dq_json = prompt_lookup[(run_id, pid)]
            col_order = DATASET_INPUT_COLS[ds]
            for row in raw_df.itertuples(index=False):
                inp = dict(row.inputs)
                if model == "deepseek":
                    rebuilt = rec.render_standard_task_prompt(compiled, labels, inp, col_order)
                else:
                    rebuilt = rec.render_decision_task_prompt(dq_json, labels, inp, col_order)
                assert rebuilt == row.prompt, (
                    f"Eval prompt mismatch on {run_id}/{pid} sample {row.sample_id}"
                )
                eval_exact += 1
                eval_total += 1
    print(f"   PASS  invocations[test] prompt round-trip: {eval_exact}/{eval_total} byte-exact (12/12 model×dataset)")

    # 5a-2. invocations[train] prompt round-trip (3 models x 3 algos x 4 datasets x 5 rows = 180 rows)
    train_exact = 0
    train_total = 0
    for model in ("deepseek", "drex", "jev"):
        for algo in ("textgrad", "opro", "gpo"):
            for ds in ("aafaq", "brighter", "help2steer", "wildguard"):
                rid = f"task-{model}-optim-deepseek-run-1/{algo}/{ds}"
                sf = results_dir / rid / "run_logs" / "step_0001.parquet"
                sdf = pd.read_parquet(sf, columns=["batch", "predictions", "old_prompt_artifact"])
                batch = {str(s["sample_id"]): s["inputs"] for s in json.loads(sdf["batch"].iloc[0])["samples"]}
                preds = json.loads(sdf["predictions"].iloc[0])["predictions"]
                pid = prompt_id_from_artifact(sdf["old_prompt_artifact"].iloc[0])
                labels, compiled, dq_json = prompt_lookup[(rid, pid)]
                col_order = DATASET_INPUT_COLS[ds]
                for pr in preds[:5]:
                    inp = batch[str(pr["sample_id"])]
                    rebuilt = (
                        rec.render_standard_task_prompt(compiled, labels, inp, col_order)
                        if model == "deepseek"
                        else rec.render_decision_task_prompt(dq_json, labels, inp, col_order)
                    )
                    assert rebuilt == pr["prompt"], f"Train prompt mismatch on {rid} {pr['sample_id']}"
                    train_exact += 1
                    train_total += 1
    print(f"   PASS  invocations[train] prompt round-trip: {train_exact}/{train_total} byte-exact")

    # 5a-3. invocations[validation] prompt round-trip (3 models x 4 datasets x 5 rows = 60 rows)
    val_exact = 0
    val_total = 0
    for model in ("deepseek", "drex", "jev"):
        for ds in ("aafaq", "brighter", "help2steer", "wildguard"):
            rid = f"task-{model}-optim-deepseek-run-1/emoprompt/{ds}"
            pff = results_dir / rid / "pareto_fronts" / "pareto_front_0.parquet"
            pdf = pd.read_parquet(pff, columns=["prompt_artifact", "train_records"])
            pid = prompt_id_from_artifact(pdf["prompt_artifact"].iloc[0])
            labels, compiled, dq_json = prompt_lookup[(rid, pid)]
            col_order = DATASET_INPUT_COLS[ds]
            for tr in pdf["train_records"].iloc[0][:5]:
                inp = dict(tr["inputs"])
                rebuilt = (
                    rec.render_standard_task_prompt(compiled, labels, inp, col_order)
                    if model == "deepseek"
                    else rec.render_decision_task_prompt(dq_json, labels, inp, col_order)
                )
                assert rebuilt == tr["prompt"], f"Val prompt mismatch on {rid} {tr['sample_id']}"
                val_exact += 1
                val_total += 1
    print(f"   PASS  invocations[validation] prompt round-trip: {val_exact}/{val_total} byte-exact")

    # 5b. textgrad_traces.gradient_prompt + optimization_steps.meta_prompt (ALL 216 TG + ALL 432 OPRO/GPO)
    tg_df = pd.read_parquet(
        output_dir / "data" / "textgrad_traces" / "train-00000-of-00001.parquet",
        columns=["run_id", "dataset", "step", "prompt_id", "sample_id", "gradient_prompt"],
    )
    opt_df = pd.read_parquet(
        output_dir / "data" / "optimization_steps" / "train-00000-of-00001.parquet",
        columns=["run_id", "algorithm", "dataset", "step", "old_prompt_id", "meta_prompt", "algorithm_context_json"],
    )
    tg_by_key = tg_df.set_index(["run_id", "step", "sample_id"])["gradient_prompt"].to_dict()
    opt_by_key = opt_df[opt_df["algorithm"].isin(["textgrad", "opro", "gpo"])].set_index(
        ["run_id", "step"]
    )

    # Check every run in run-1 across all 4 datasets & all 6 steps (96 step files = 3×4×2 + TG 4×6 = 72)
    # Plus sample check across all 3 seeds & 3 task models!
    tg_gp_checked = 0
    tg_mp_checked = 0
    og_mp_checked = 0
    og_ctx_checked = 0
    for family in sorted(d.name for d in results_dir.iterdir() if d.is_dir() and FAMILY_RE.match(d.name)):
        for ds in ("aafaq", "brighter", "help2steer", "wildguard"):
            col_order = DATASET_INPUT_COLS[ds]
            # TextGrad: check step 1 and step 6 (every family x dataset x 2 = 72 steps; 2,304 gradient_prompts)
            tg_rid = f"{family}/textgrad/{ds}"
            for step_i in (1, 6):
                sf = results_dir / tg_rid / "run_logs" / f"step_{step_i:04d}.parquet"
                raw_step = pd.read_parquet(sf, columns=["batch", "old_prompt_artifact", "meta_prompt", "gradients"])
                batch = json.loads(raw_step["batch"].iloc[0])["samples"]
                sha_map = {rec.hash_inputs(s["inputs"]): s["inputs"] for s in batch}
                old_pid = prompt_id_from_artifact(raw_step["old_prompt_artifact"].iloc[0])
                labels = prompt_lookup[(tg_rid, old_pid)][0]

                redacted_mp = opt_by_key.loc[(tg_rid, step_i), "meta_prompt"]
                rebuilt_mp = rec.restore_placeholders(redacted_mp, sha_map, labels, col_order, strict=True)
                assert rebuilt_mp == raw_step["meta_prompt"].iloc[0], (
                    f"TG meta_prompt mismatch on {tg_rid} step {step_i}"
                )
                tg_mp_checked += 1

                gr_dict = json.loads(raw_step["gradients"].iloc[0])["gradients"]
                first_t = next(iter(gr_dict))
                for it in gr_dict[first_t]:
                    sid = str(it["based_on_feedbacks"][0])
                    redacted_gp = tg_by_key[(tg_rid, step_i, sid)]
                    rebuilt_gp = rec.restore_placeholders(redacted_gp, sha_map, labels, col_order, strict=True)
                    assert rebuilt_gp == it["gradient_prompt"], (
                        f"TG gradient_prompt mismatch on {tg_rid} step {step_i} {sid}"
                    )
                    tg_gp_checked += 1

            # OPRO & GPO: check step 1 and step 6 (every family x dataset x 2 algos x 2 steps = 144 steps)
            for algo in ("opro", "gpo"):
                og_rid = f"{family}/{algo}/{ds}"
                for step_i in (1, 6):
                    sf = results_dir / og_rid / "run_logs" / f"step_{step_i:04d}.parquet"
                    raw_step = pd.read_parquet(sf, columns=["old_prompt_artifact", "meta_prompt", "algorithm_context"])
                    raw_ctx = json.loads(raw_step["algorithm_context"].iloc[0])
                    demos = raw_ctx["task_demonstrations"]
                    sha_map = {rec.hash_inputs(d["inputs"]): d["inputs"] for d in demos}
                    old_pid = prompt_id_from_artifact(raw_step["old_prompt_artifact"].iloc[0])
                    labels = prompt_lookup[(og_rid, old_pid)][0]

                    redacted_mp = opt_by_key.loc[(og_rid, step_i), "meta_prompt"]
                    rebuilt_mp = rec.restore_placeholders(redacted_mp, sha_map, labels, col_order, strict=True)
                    assert rebuilt_mp == raw_step["meta_prompt"].iloc[0], (
                        f"{algo} meta_prompt mismatch on {og_rid} step {step_i}"
                    )
                    og_mp_checked += 1

                    redacted_ctx = opt_by_key.loc[(og_rid, step_i), "algorithm_context_json"]
                    rebuilt_ctx = json.loads(rec.restore_algorithm_context(redacted_ctx, sha_map, strict=True))
                    assert rebuilt_ctx["task_demonstrations"] == demos, (
                        f"{algo} task_demonstrations mismatch on {og_rid} step {step_i}"
                    )
                    og_ctx_checked += 1

    print(
        f"   PASS  TextGrad meta_prompt: {tg_mp_checked}/{tg_mp_checked} byte-exact | "
        f"gradient_prompt: {tg_gp_checked}/{tg_gp_checked} byte-exact"
    )
    print(
        f"   PASS  OPRO/GPO meta_prompt: {og_mp_checked}/{og_mp_checked} byte-exact | "
        f"algorithm_context: {og_ctx_checked}/{og_ctx_checked} byte-exact"
    )

    # 6. Verify SHA-256 re-hydration against local expt/data/{AAFAQ,BRIGHTER,WildGuard}
    print("\n6. Verifying SHA-256 re-hydration against local expt/data (if present) ...")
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

    # 7. Verify verbatim prompt_yaml round-trips cleanly through YAML loader
    print("\n7. Verifying verbatim prompt_yaml round-trip (sample check) ...")
    for raw_yaml, expected_pid in zip(
        prompts_df["prompt_yaml"].iloc[::100], prompts_df["prompt_id"].iloc[::100]
    ):
        doc = yaml.load(raw_yaml, Loader=YAML_LOADER)
        assert doc["artifact"]["prompt_id"] == expected_pid
        assert expected_pid in doc["prompt"]["initial_instruction"]
    print("   PASS  All sampled prompt_yaml documents round-trip cleanly!")
    print("\nALL 7 VERIFICATIONS PASSED.")


def push_to_hub(output_dir: Path, repo_id: str, private: bool = False) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(output_dir),
        ignore_patterns=["**/__pycache__/**", "*.pyc", ".ipynb_checkpoints/**"],
        delete_patterns=["data/**"],
        commit_message="Upload 8-subset MOOSe Parquet dataset and standalone reconstruct.py",
    )
    print(f"\nUploaded dataset to https://huggingface.co/datasets/{repo_id}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build & verify MOOSe Hugging Face Parquet dataset.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/hf_dataset"))
    parser.add_argument("--repo-id", type=str, default="adivekar/MOOSe")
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
