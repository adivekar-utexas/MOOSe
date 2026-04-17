"""Crash-safe per-mode parquet writer.

Each call appends one sample's rows as a new parquet file under
<output_dir>/<mode>/part_<sample_id>.parquet. After extraction completes for a
mode, `finalize_mode` concatenates the parts into <output_dir>/<mode>.parquet
and deletes the parts directory. This keeps the run resumable mid-extraction
(a crash only loses the in-flight sample) and avoids O(N^2) read-rewrite
concatenation.
"""

from __future__ import annotations

import glob
import os
import re
import shutil
from typing import List

import pandas as pd


_SAFE_RE = re.compile(r"[^A-Za-z0-9_.-]")


def _safe(s: str) -> str:
    return _SAFE_RE.sub("_", s)


def mode_parts_dir(output_dir: str, mode_name: str) -> str:
    return os.path.join(output_dir, f"{_safe(mode_name)}__parts")


def append_sample(output_dir: str, mode_name: str, df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    os.makedirs(mode_parts_dir(output_dir, mode_name), exist_ok=True)
    sample_id = str(df["sample_id"].iloc[0])
    path = os.path.join(
        mode_parts_dir(output_dir, mode_name), f"part_{_safe(sample_id)}.parquet"
    )
    df.to_parquet(path, engine="pyarrow")
    return path


def finalize_mode(output_dir: str, mode_name: str) -> str:
    """Concatenate parts into `<output_dir>/<mode>.parquet` and delete parts."""
    parts_dir = mode_parts_dir(output_dir, mode_name)
    pattern = os.path.join(parts_dir, "part_*.parquet")
    paths = sorted(glob.glob(pattern))
    target = os.path.join(output_dir, f"{_safe(mode_name)}.parquet")
    if not paths:
        return target
    dfs: List[pd.DataFrame] = [pd.read_parquet(p, engine="pyarrow") for p in paths]
    merged = pd.concat(dfs, ignore_index=True)
    os.makedirs(output_dir, exist_ok=True)
    merged.to_parquet(target, engine="pyarrow")
    shutil.rmtree(parts_dir, ignore_errors=True)
    return target


def completed_sample_ids(output_dir: str, mode_name: str) -> List[str]:
    """Return sample_ids already written to the parts dir (resume support)."""
    parts_dir = mode_parts_dir(output_dir, mode_name)
    if not os.path.isdir(parts_dir):
        return []
    ids = []
    for p in glob.glob(os.path.join(parts_dir, "part_*.parquet")):
        base = os.path.basename(p)
        sid = base[len("part_"):-len(".parquet")]
        ids.append(sid)
    return ids
