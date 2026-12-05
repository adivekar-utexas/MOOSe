"""One-off conversion of run directories to the current artifact layout.

- ``prompts/prompt_<ts>_id_<id>.json`` -> prompt-config ``.yaml`` (same ID and content).
- ``best_prompt.json`` / ``best_prompt.yaml`` -> ``best_macro.yaml``.
- EmoPrompt ``Pareto-Front.json`` -> ``pareto-front.yaml``.
- Every ``prompts/...json`` reference in ``run_summary.json``, the front manifest,
  ``run_logs/*.parquet`` and ``pareto_fronts/*.parquet`` is rewritten, and
  ``run_summary.json`` artifact keys are renamed.

Prompt IDs and content are unchanged, so existing ``evals/`` results stay valid.
Already converted runs are left as they are.

Usage:
    python expt/migrate_prompts_to_yaml.py
        Every run below outputs/deepseek-decisions and outputs/decisions
        (outputs/<family>/<algorithm>/<dataset>).
    python expt/migrate_prompts_to_yaml.py <run_dir> [<run_dir> ...]
    python expt/migrate_prompts_to_yaml.py --all outputs
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

from prompt_moose.prompt_artifacts import (BEST_MACRO_FILE, PARETO_FRONT_FILE, dump_yaml, load_yaml,
                                         read_saved_prompt, write_saved_prompt)
from prompt_moose.prompt_template import PromptTemplate

_REFERENCE = re.compile(r"(prompts[\\/]+prompt_\d{14}_id_[0-9a-f]{6})\.json")
_LEGACY_BEST = ("best_prompt.json", "best_prompt.yaml")
_LEGACY_FRONT = "Pareto-Front.json"
DEFAULT_ROOTS = tuple(Path(__file__).resolve().parent.parent / "outputs" / family
                      for family in ("deepseek-decisions", "decisions"))


def _rewrite(value):
    if isinstance(value, str):
        return _REFERENCE.sub(r"\1.yaml", value)
    if isinstance(value, dict):
        return {key: _rewrite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(item) for item in value]
    return value


def _rewrite_summary(path: Path) -> None:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as stream:
        document = _rewrite(json.load(stream))
    best = document.pop("best_prompt_artifact", None)
    if best is not None:
        document["best_macro_artifact"] = BEST_MACRO_FILE
    if document.get("pareto_front_artifact") == _LEGACY_FRONT:
        document["pareto_front_artifact"] = PARETO_FRONT_FILE
    with path.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False)


def _rewrite_parquets(directory: Path) -> None:
    for path in sorted(directory.glob("*.parquet")):
        frame = pd.read_parquet(path)
        changed = False
        for column in [c for c in frame.columns if frame[c].dtype == object]:
            updated = frame[column].map(_rewrite)
            if not updated.equals(frame[column]):
                frame[column] = updated
                changed = True
        if changed:
            frame.to_parquet(path, engine="pyarrow", index=False)


def _convert_best(run_dir: Path) -> None:
    for name in _LEGACY_BEST:
        source = run_dir / name
        if source.is_file():
            if source.suffix == ".json":
                with source.open(encoding="utf-8") as stream:
                    document = json.load(stream)
            else:
                document = load_yaml(source)
            (run_dir / BEST_MACRO_FILE).write_text(dump_yaml(document), encoding="utf-8")
            source.unlink()


def _convert_front(run_dir: Path) -> None:
    source = run_dir / _LEGACY_FRONT
    if source.is_file():
        with source.open(encoding="utf-8") as stream:
            manifest = _rewrite(json.load(stream))
        (run_dir / PARETO_FRONT_FILE).write_text(dump_yaml(manifest), encoding="utf-8")
        source.unlink()


def migrate(run_dir: Path) -> int:
    """Convert one run directory in place; returns the number of converted prompt files."""
    converted = 0
    for source in sorted((run_dir / "prompts").glob("prompt_*_id_*.json")):
        with source.open(encoding="utf-8") as stream:
            saved = json.load(stream)
        target = source.with_suffix(".yaml")
        write_saved_prompt(target, saved)
        if read_saved_prompt(target) != saved:
            raise ValueError(f"{target}: YAML conversion changed the artifact")
        PromptTemplate.from_artifact(read_saved_prompt(target))
        source.unlink()
        converted += 1
    _convert_best(run_dir)
    _convert_front(run_dir)
    _rewrite_summary(run_dir / "run_summary.json")
    _rewrite_parquets(run_dir / "run_logs")
    _rewrite_parquets(run_dir / "pareto_fronts")
    return converted


def find_runs(root: Path) -> list[Path]:
    """Run directories below *root*: those with a run_summary.json or a prompts/ directory."""
    runs = {path.parent for path in root.rglob("run_summary.json")}
    runs.update(path.parent for path in root.rglob("prompts") if path.is_dir())
    return sorted(runs)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path,
                        help="Run directories (roots with --all); default: every run below "
                             + " and ".join(str(root) for root in DEFAULT_ROOTS))
    parser.add_argument("--all", action="store_true", help="Treat paths as roots; migrate every run directory below them.")
    args = parser.parse_args(argv)
    roots = args.paths or list(DEFAULT_ROOTS)
    if args.all or not args.paths:
        missing = [root for root in roots if not root.is_dir()]
        for root in missing:
            print(f"{root}: not found, skipped", file=sys.stderr)
        runs = [run for root in roots if root.is_dir() for run in find_runs(root)]
    else:
        runs = list(args.paths)
    failures = []
    total = 0
    for run_dir in runs:
        try:
            converted = migrate(run_dir)
        except (OSError, ValueError) as exc:
            print(f"{run_dir}: failed: {exc}", file=sys.stderr)
            failures.append(run_dir)
            continue
        total += converted
        print(f"{run_dir}: converted {converted} prompt file(s)")
    print(f"Converted {total} prompt file(s) in {len(runs) - len(failures)} run(s)")
    if failures:
        print(f"Failed runs: {', '.join(map(str, failures))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
