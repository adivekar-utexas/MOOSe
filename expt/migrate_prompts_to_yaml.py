"""One-off conversion of run directories saved with JSON prompt artifacts to YAML.

Rewrites ``prompts/prompt_<ts>_id_<id>.json`` as prompt-config YAML, ``best_prompt.json``
as ``best_prompt.yaml``, and every ``prompts/...json`` reference in ``run_summary.json``,
``Pareto-Front.json``, ``run_logs/*.parquet`` and ``pareto_fronts/*.parquet``.
Prompt IDs and content are unchanged, so existing ``evals/`` results stay valid.

Usage:
    python expt/migrate_prompts_to_yaml.py <run_dir> [<run_dir> ...]
    python expt/migrate_prompts_to_yaml.py --all outputs
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

from prompt_moo.prompt_artifacts import dump_yaml, read_saved_prompt, write_saved_prompt
from prompt_moo.prompt_template import PromptTemplate

_REFERENCE = re.compile(r"(prompts[\\/]+prompt_\d{14}_id_[0-9a-f]{6})\.json")


def _rewrite(value):
    if isinstance(value, str):
        return _REFERENCE.sub(r"\1.yaml", value)
    if isinstance(value, dict):
        return {key: _rewrite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item) for item in value]
    return value


def _rewrite_json(path: Path) -> None:
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            document = json.load(stream)
        document = _rewrite(document)
        if path.name == "run_summary.json" and document.get("best_prompt_artifact") == "best_prompt.json":
            document["best_prompt_artifact"] = "best_prompt.yaml"
        with path.open("w", encoding="utf-8") as stream:
            json.dump(document, stream, indent=2, ensure_ascii=False)


def _rewrite_parquets(directory: Path) -> None:
    for path in sorted(directory.glob("*.parquet")):
        frame = pd.read_parquet(path)
        columns = [c for c in frame.columns if frame[c].dtype == object]
        changed = False
        for column in columns:
            updated = frame[column].map(_rewrite)
            if not updated.equals(frame[column]):
                frame[column] = updated
                changed = True
        if changed:
            frame.to_parquet(path, engine="pyarrow", index=False)


def migrate(run_dir: Path) -> int:
    """Convert one run directory in place; returns the number of converted prompt files."""
    prompts = run_dir / "prompts"
    converted = 0
    for source in sorted(prompts.glob("prompt_*_id_*.json")):
        with source.open(encoding="utf-8") as stream:
            saved = json.load(stream)
        target = source.with_suffix(".yaml")
        write_saved_prompt(target, saved)
        if read_saved_prompt(target) != saved:
            raise ValueError(f"{target}: YAML conversion changed the artifact")
        PromptTemplate.from_artifact(read_saved_prompt(target))
        source.unlink()
        converted += 1
    best = run_dir / "best_prompt.json"
    if best.is_file():
        with best.open(encoding="utf-8") as stream:
            document = json.load(stream)
        (run_dir / "best_prompt.yaml").write_text(dump_yaml(document), encoding="utf-8")
        best.unlink()
    _rewrite_json(run_dir / "run_summary.json")
    _rewrite_json(run_dir / "Pareto-Front.json")
    _rewrite_parquets(run_dir / "run_logs")
    _rewrite_parquets(run_dir / "pareto_fronts")
    return converted


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--all", action="store_true", help="Treat paths as roots; migrate every run_summary.json directory below them.")
    args = parser.parse_args(argv)
    runs = ([summary.parent for root in args.paths for summary in sorted(root.rglob("run_summary.json"))]
            if args.all else args.paths)
    for run_dir in runs:
        print(f"{run_dir}: converted {migrate(run_dir)} prompt file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
