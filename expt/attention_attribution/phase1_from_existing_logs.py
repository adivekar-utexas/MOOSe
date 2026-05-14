"""Build ``optimized_prompts.json`` from pre-existing TextGrad run directories.

Skips the Phase 1 optimization sweep (no API calls, no TextGrad re-runs) by
re-using run directories already saved on disk — e.g. the ``val=none`` runs
from the When-Gradients-Collide experiments at
``/Users/ashziz/Code/AMLC/When-Gradients-Collide-Data``.

Folder naming convention expected (customize via --multitask-pattern /
--single-task-pattern if your layout differs):

  Multi-task modes:
    TextGrad-<Dataset>-<date>-<MODE>-val=<gate>-<run_id>/run/
    where MODE ∈ {SSS, SSC, SCC, CCC}

  SINGLE_TASK per-criterion:
    TextGrad-<Dataset>-<date>-<any-prefix>-val=<gate>-task=<CRITERION>-<run_id>/run/

Each matched folder must contain ``eval_step_*.parquet`` and
``run_logs/step_*.parquet`` (standard TextGrad outputs).

Usage:
  python -m expt.attention_attribution.phase1_from_existing_logs \\
      --logs-root /Users/ashziz/Code/AMLC/When-Gradients-Collide-Data \\
      --run-id run_1 \\
      --dataset SummEval --data-dir expt \\
      --output-dir Results_attn_attri/previous_logs

The script emits ``<output-dir>/optimized_prompts.json``, drop-in compatible
with phase2_extract.py et al.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple


def _criteria_for_dataset(dataset_name: str) -> Tuple[str, ...]:
    """Read the criterion list from the Dataset subclass's `tasks` ClassVar.

    Doesn't load data — only inspects the class. Works for SummEval (4),
    WildGuard (3), BRIGHTER (5), and any other registered Dataset subclass.
    """
    import dataset as _dataset_module  # noqa: F401  — registers all classes
    cls = getattr(_dataset_module, dataset_name, None)
    if cls is None:
        raise ValueError(
            f"Dataset class {dataset_name!r} not found in expt/dataset.py. "
            f"Available: {[n for n in dir(_dataset_module) if n[0].isupper()]}"
        )
    return tuple(t.task_name for t in cls.tasks)


def _default_multitask_pattern() -> re.Pattern:
    # Group the MODE token (one of 4) and the run id.
    return re.compile(
        r"^TextGrad-(?P<dataset>[^-]+)-(?P<date>[^-]+)-"
        r"(?P<mode>SSS|SSC|SCC|CCC)-val=(?P<gate>[^-]+)-(?P<run>run_\d+)$"
    )


def _default_single_task_pattern() -> re.Pattern:
    # Matches: TextGrad-<ds>-<date>-<anything>-val=<gate>-task=<crit>-run_N
    # The "anything" segment absorbs the literal "CCC" used in the source-of-
    # record naming, but isn't required to equal that token.
    return re.compile(
        r"^TextGrad-(?P<dataset>[^-]+)-(?P<date>[^-]+)-"
        r"(?P<prefix>[^-]+)-val=(?P<gate>[^-]+)-"
        r"task=(?P<criterion>[A-Za-z_]+)-(?P<run>run_\d+)$"
    )


def _scan_logs_root(
    logs_root: str,
    dataset_name: str,
    run_id: str,
    gate: Optional[str],
    multitask_re: re.Pattern,
    single_task_re: re.Pattern,
    criteria: Tuple[str, ...],
) -> Tuple[Dict[str, str], Dict[str, str], List[str]]:
    """Scan logs_root; return (mode→run_path, criterion→run_path, warnings).

    Each returned path points at the *inner* ``run/`` subdirectory, which is
    where ``eval_step_*.parquet`` lives.
    """
    if not os.path.isdir(logs_root):
        raise FileNotFoundError(f"logs-root {logs_root!r} does not exist.")
    mode_to_dir: Dict[str, str] = {}
    crit_to_dir: Dict[str, str] = {}
    warnings: List[str] = []

    for entry in sorted(os.listdir(logs_root)):
        folder = os.path.join(logs_root, entry)
        if not os.path.isdir(folder):
            continue

        m = multitask_re.match(entry)
        if m:
            if m.group("dataset") != dataset_name:
                continue
            if m.group("run") != run_id:
                continue
            if gate is not None and m.group("gate") != gate:
                continue
            mode = m.group("mode")
            inner = os.path.join(folder, "run")
            if not os.path.isdir(inner):
                warnings.append(f"missing inner 'run/' dir in {entry}")
                continue
            if mode in mode_to_dir:
                warnings.append(
                    f"duplicate match for mode {mode!r}: kept "
                    f"{mode_to_dir[mode]!r}, ignored {inner!r}"
                )
                continue
            mode_to_dir[mode] = inner
            continue

        m = single_task_re.match(entry)
        if m:
            if m.group("dataset") != dataset_name:
                continue
            if m.group("run") != run_id:
                continue
            if gate is not None and m.group("gate") != gate:
                continue
            crit = m.group("criterion")
            if crit not in criteria:
                warnings.append(
                    f"unknown criterion {crit!r} in {entry}; expected one of "
                    f"{criteria}. Skipping."
                )
                continue
            inner = os.path.join(folder, "run")
            if not os.path.isdir(inner):
                warnings.append(f"missing inner 'run/' dir in {entry}")
                continue
            if crit in crit_to_dir:
                warnings.append(
                    f"duplicate match for criterion {crit!r}: kept "
                    f"{crit_to_dir[crit]!r}, ignored {inner!r}"
                )
                continue
            crit_to_dir[crit] = inner

    return mode_to_dir, crit_to_dir, warnings


def _parse_args(argv: List[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build optimized_prompts.json from existing TextGrad run logs."
    )
    p.add_argument("--logs-root", required=True,
                   help="Directory containing TextGrad-<ds>-<date>-<MODE>-* "
                        "folders.")
    p.add_argument("--run-id", required=True, choices=["run_1", "run_2", "run_3"],
                   help="Which replicate to use for every mode/criterion.")
    p.add_argument("--dataset", default="SummEval",
                   help="Dataset name expected in the folder prefix.")
    p.add_argument("--data-dir", required=True,
                   help="Directory containing <Dataset>/<Dataset>-{train,test}.parquet.")
    p.add_argument("--output-dir", default="Results_attn_attri/previous_logs",
                   help="Where to write optimized_prompts.json.")
    p.add_argument("--gate", default="none",
                   help="val=<gate> tag to filter by. Default 'none' to match "
                        "the validation-off runs used by this project.")
    p.add_argument("--llm-family", default="qwen3",
                   help="Key into expt.runner.LLM_CONFIGS that matches the LLM "
                        "these runs used. Baked into the artifact's metadata.")
    p.add_argument("--local-model-id", default="Qwen/Qwen3-8B",
                   help="HuggingFace id of the matching local weights for Phase 2.")
    p.add_argument("--modes", default="SSS,SSC,SCC,CCC",
                   help="Comma-separated multi-task modes to include.")
    p.add_argument("--include-single-task", action="store_true", default=True,
                   help="Emit the SINGLE_TASK block if per-criterion runs are "
                        "found. On by default.")
    p.add_argument("--no-single-task", dest="include_single_task",
                   action="store_false",
                   help="Skip the SINGLE_TASK block even if runs are present.")
    p.add_argument("--allow-missing", action="store_true", default=False,
                   help="If set, continue even if some modes/criteria have no "
                        "matching folder. Otherwise fail fast.")
    p.add_argument("--dry-run", action="store_true", default=False,
                   help="Print the planned (mode|criterion) -> run_dir mapping "
                        "and exit without writing.")
    p.add_argument("--step", default="best",
                   help="Which step to extract the optimized instruction from. "
                        "Options: 'best' (default — highest task-averaged "
                        "Spearman), 'last' (highest-numbered eval step), or "
                        "an integer step number (e.g. 12). The chosen step is "
                        "applied uniformly to all modes and criteria.")
    return p.parse_args(argv)


def _build_datasets_for_single_task(
    full_dataset: Any, criteria: Tuple[str, ...]
) -> Dict[str, Any]:
    """Build per-criterion dynamically-subclassed Dataset instances.

    Mirrors the pattern phase1.optimize_runner uses for SINGLE_TASK runs. The
    subclass restricts ``tasks``, ``gt_cols``, ``task_output_specs``,
    ``task_output_formats``, and ``task_losses`` to a single criterion.
    """
    cls = type(full_dataset)
    task_lookup = {t.task_name: t for t in full_dataset.tasks}
    per_crit = {}
    for crit in criteria:
        if crit not in task_lookup:
            continue
        subcls = type(
            f"{cls.__name__}_{crit}",
            (cls,),
            {
                "dataset_name": cls.dataset_name,
                "tasks": [task_lookup[crit]],
                "gt_cols": [crit],
                "task_output_specs": {
                    crit: cls.task_output_specs[crit],
                },
                "task_output_formats": {
                    crit: cls.task_output_formats[crit],
                },
                "task_losses": {
                    crit: cls.task_losses.get(crit, "accuracy"),
                },
            },
        )
        per_crit[crit] = subcls(data_dir=full_dataset.data_dir)
    return per_crit


def main(argv: List[str] | None = None) -> int:
    args = _parse_args(argv if argv is not None else sys.argv[1:])

    # Defer dataset imports so --dry-run works on machines without the full
    # expt environment (e.g. a laptop to sanity-check the scan).
    multitask_re = _default_multitask_pattern()
    single_task_re = _default_single_task_pattern()

    requested_modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    criteria = _criteria_for_dataset(args.dataset)
    print(f"Dataset={args.dataset!r}, criteria={criteria}")

    print(f"Scanning {args.logs_root!r} for run_id={args.run_id!r}, "
          f"gate={args.gate!r}, dataset={args.dataset!r}")
    mode_to_dir, crit_to_dir, warnings = _scan_logs_root(
        logs_root=args.logs_root, dataset_name=args.dataset,
        run_id=args.run_id, gate=args.gate,
        multitask_re=multitask_re, single_task_re=single_task_re,
        criteria=criteria,
    )
    for w in warnings:
        print(f"  [warn] {w}", file=sys.stderr)

    print("\n--- Multi-task modes ---")
    for m in requested_modes:
        loc = mode_to_dir.get(m, "<MISSING>")
        print(f"  {m:<5} -> {loc}")
    print("\n--- SINGLE_TASK criteria ---")
    for c in criteria:
        loc = crit_to_dir.get(c, "<MISSING>")
        print(f"  {c:<12} -> {loc}")

    missing_modes = [m for m in requested_modes if m not in mode_to_dir]
    missing_crits = (
        [c for c in criteria if c not in crit_to_dir]
        if args.include_single_task else []
    )
    if (missing_modes or missing_crits) and not args.allow_missing:
        raise SystemExit(
            f"Missing required runs (pass --allow-missing to continue anyway):\n"
            f"  modes: {missing_modes}\n"
            f"  single-task criteria: {missing_crits}"
        )

    if args.dry_run:
        print("\n--dry-run set; exiting without writing artifact.")
        return 0

    # Import the heavy bits only now that we know we're actually producing
    # an artifact.
    from prompt_moo.data_input import Dataset
    import dataset as _dataset_module  # noqa: F401 — register built-in datasets

    from expt.attention_attribution.phase1.artifact_writer import (
        write_optimized_prompts,
    )

    full_dataset = Dataset.of(args.dataset, data_dir=args.data_dir)
    task_lookup = {t.task_name: t for t in full_dataset.tasks}

    # Build the kwargs for write_optimized_prompts.
    multitask_runs: Dict[str, Dict[str, Any]] = {
        m: {"run_dir": mode_to_dir[m], "dataset": full_dataset}
        for m in requested_modes if m in mode_to_dir
    }

    single_task_runs: Optional[Dict[str, Dict[str, Any]]] = None
    if args.include_single_task and crit_to_dir:
        per_crit_ds = _build_datasets_for_single_task(full_dataset, criteria)
        single_task_runs = {
            c: {
                "run_dir": crit_to_dir[c],
                "dataset": per_crit_ds[c],
                "task": task_lookup[c],
            }
            for c in criteria if c in crit_to_dir
        }

    # Parse the step selector. Accept "best", "last", or an integer.
    step_policy: Any
    if args.step in ("best", "last"):
        step_policy = args.step
    else:
        try:
            step_policy = int(args.step)
        except ValueError:
            raise SystemExit(
                f"--step must be 'best', 'last', or an integer; got {args.step!r}"
            )
    print(f"\nStep-selection policy: {step_policy!r}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "optimized_prompts.json")
    written = write_optimized_prompts(
        output_path=out_path,
        multitask_runs=multitask_runs,
        single_task_runs=single_task_runs,
        dataset_for_full_prompt=full_dataset,
        llm_family=args.llm_family,
        local_model_id=args.local_model_id,
        step_policy=step_policy,
    )
    print(f"\nWrote {written}")
    print(
        f"\nNext steps:\n"
        f"  # Phase 2 — attention extraction (remote GPU)\n"
        f"  CUDA_VISIBLE_DEVICES=0 python -m "
        f"expt.attention_attribution.phase2_extract \\\n"
        f"      --artifact {out_path} \\\n"
        f"      --data-dir {args.data_dir} \\\n"
        f"      --modes {','.join(requested_modes)}"
        f"{',SINGLE_TASK' if single_task_runs else ''} \\\n"
        f"      --output-dir {args.output_dir}/attn\n\n"
        f"  # Phase 3 — routing matrices (CPU)\n"
        f"  python -m expt.attention_attribution.phase3_analyze \\\n"
        f"      --phase2-dir {args.output_dir}/attn \\\n"
        f"      --modes {','.join(requested_modes)}"
        f"{',SINGLE_TASK' if single_task_runs else ''} \\\n"
        f"      --output-dir {args.output_dir}/figures"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
