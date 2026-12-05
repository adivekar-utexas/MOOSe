"""Score carried-forward prompts of every run in a family from existing eval parquets.

Usage:
    python expt/eval_carried_forward.py decisions
    python expt/eval_carried_forward.py deepseek-decisions
    python expt/eval_carried_forward.py D:/promptMOOC/outputs/decisions

A family is ``outputs/<pair>/<algorithm>/<dataset>`` (see expt/scripts/run_family.sh).
For every run with GPO/OPRO-style acceptance logs, the prompt carried forward at
each step (the new prompt when accepted, else the old one; step 0 is the initial
prompt) is scored from ``evals/eval_prompt_id_<id>.parquet``. No model calls are
made. Runs without acceptance logs (e.g. EmoPrompt population ledgers) are skipped.

Writes ``<family>/carried_forward_metrics.csv`` with columns:
algo, dataset, step, prompt_id, prompt_accepted, performance (JSON per-task
metrics), macro_f1 (mean of per-task macro F1), macro_f1_delta_prev (vs. the
previous step) and macro_f1_delta_initial (vs. step 0).
"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

from prompt_moose.metrics import F1, Accuracy
from prompt_moose.observability import ObservabilityManager
from prompt_moose.prompt_artifacts import read_saved_prompt, validate_prompt_id

ROOT = Path(__file__).resolve().parent.parent
CSV_NAME = "carried_forward_metrics.csv"
COLUMNS = ["algo", "dataset", "step", "prompt_id", "prompt_accepted", "performance",
           "macro_f1", "macro_f1_delta_prev", "macro_f1_delta_initial"]
_ARTIFACT_NAME = re.compile(r"prompt_\d{14}_id_([0-9a-f]{6})\.(yaml|json)")


class NotCarriedForwardRun(ValueError):
    """The run has no one-row-per-step acceptance log (e.g. EmoPrompt, GEPA)."""


def resolve_family(family):
    path = Path(family)
    if path.is_dir():
        return path.resolve()
    path = ROOT / "outputs" / family
    if not path.is_dir():
        raise ValueError(f"Family directory not found: {family} (also tried {path})")
    return path.resolve()


def family_runs(family_dir):
    """``(algo, dataset, run_dir)`` for every run below ``family/<algo>/<dataset>``."""
    return [(run.parent.name, run.name, run)
            for run in sorted(Path(family_dir).glob("*/*"))
            if (run / "run_logs").is_dir() or (run / "run_logs.parquet").is_file()]


def artifact_prompt_id(output_dir, reference):
    """Prompt ID of a saved prompt artifact (current YAML or legacy JSON layout)."""
    artifact = (output_dir / reference.replace("\\", "/")).resolve()
    if not artifact.is_relative_to(output_dir):
        raise ValueError(f"Prompt artifact is outside the run directory: {reference}")
    if artifact.suffix == ".json":
        prompt_id = json.loads(artifact.read_text(encoding="utf-8"))["prompt_id"]
    else:
        prompt_id = read_saved_prompt(artifact)["prompt_id"]
    prompt_id = validate_prompt_id(prompt_id)
    match = _ARTIFACT_NAME.fullmatch(artifact.name)
    if match is None or match.group(1) != prompt_id:
        raise ValueError(f"Artifact does not match prompt ID {prompt_id}: {reference}")
    return prompt_id


def carried_forward_prompts(output_dir):
    """Step-to-prompt timeline from the accepted artifact references; step 0 is the initial prompt."""
    output_dir = Path(output_dir).resolve()
    logs = ObservabilityManager.read_run_logs(str(output_dir))
    required = {"step", "prompt_accepted", "old_prompt_artifact", "new_prompt_artifact"}
    if logs.empty:
        raise NotCarriedForwardRun("Run contains no optimization steps")
    missing = required.difference(logs.columns)
    if missing:
        raise NotCarriedForwardRun(
            "Expected GPO/OPRO logs with prompt acceptance and artifact references; "
            f"missing columns: {', '.join(sorted(missing))}"
        )
    if logs["step"].duplicated().any():
        raise NotCarriedForwardRun("Expected one row per step (GPO/OPRO), not a population ledger")
    timeline = []
    for _, row in logs.sort_values("step").iterrows():
        accepted = row["prompt_accepted"]
        if not isinstance(accepted, bool):
            raise ValueError(f"Step {row['step']}: prompt_accepted must be a boolean")
        if not timeline:
            initial = row["old_prompt_artifact"]
            if not isinstance(initial, str) or not initial:
                raise ValueError(f"Step {row['step']}: missing initial prompt artifact")
            timeline.append({"step": 0, "prompt_accepted": None,
                             "prompt_id": artifact_prompt_id(output_dir, initial),
                             "prompt_artifact": initial})
        reference = row["new_prompt_artifact" if accepted else "old_prompt_artifact"]
        if not isinstance(reference, str) or not reference:
            raise ValueError(f"Step {row['step']}: missing carried-forward prompt artifact")
        timeline.append({
            "step": int(row["step"]),
            "prompt_accepted": accepted,
            "prompt_id": artifact_prompt_id(output_dir, reference),
            "prompt_artifact": reference,
        })
    return timeline


def eval_path(output_dir, prompt_id):
    return Path(output_dir) / "evals" / f"eval_prompt_id_{prompt_id}.parquet"


def prompt_performance(path):
    """Per-task accuracy/macro-F1 recomputed from gt_/pred_ columns, and their mean macro F1."""
    frame = pd.read_parquet(path)
    tasks = [col[3:] for col in frame.columns
             if col.startswith("gt_") and f"pred_{col[3:]}" in frame.columns]
    if not tasks:
        raise ValueError(f"No gt_<task>/pred_<task> column pairs in {path}")
    performance = {}
    for task in tasks:
        pairs = frame[[f"gt_{task}", f"pred_{task}"]].dropna()
        y_true, y_pred = pairs.iloc[:, 0].tolist(), pairs.iloc[:, 1].tolist()
        performance[task] = {
            "accuracy": Accuracy.compute(y_true=y_true, y_pred=y_pred) if len(pairs) else None,
            "f1": F1.compute(y_true=y_true, y_pred=y_pred) if len(pairs) else None,
            "valid_pairs": len(pairs),
            "num_samples": len(frame),
        }
    f1s = [scores["f1"] for scores in performance.values() if scores["f1"] is not None]
    macro_f1 = sum(f1s) / len(f1s) if len(f1s) == len(tasks) else math.nan
    return performance, macro_f1


def run_rows(algo, dataset, output_dir):
    rows, missing = [], []
    initial = previous = math.nan
    for entry in carried_forward_prompts(output_dir):
        path = eval_path(output_dir, entry["prompt_id"])
        if path.is_file():
            performance, macro_f1 = prompt_performance(path)
        else:
            performance, macro_f1 = {}, math.nan
            missing.append(entry["prompt_id"])
        if entry["step"] == 0:
            initial = macro_f1
        rows.append({
            "algo": algo, "dataset": dataset, "step": entry["step"],
            "prompt_id": entry["prompt_id"], "prompt_accepted": entry["prompt_accepted"],
            "performance": json.dumps(performance, sort_keys=True),
            "macro_f1": macro_f1,
            "macro_f1_delta_prev": macro_f1 - previous,
            "macro_f1_delta_initial": macro_f1 - initial,
        })
        previous = macro_f1
    return rows, list(dict.fromkeys(missing))


def _fmt(value):
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:+.4f}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", help="Family name under outputs/ (e.g. decisions) or a family directory path")
    args = parser.parse_args(argv)
    try:
        family_dir = resolve_family(args.family)
        runs = family_runs(family_dir)
        if not runs:
            raise ValueError(f"No <algo>/<dataset> runs with run_logs found in {family_dir}")
        rows = []
        for algo, dataset, output_dir in runs:
            try:
                run, missing = run_rows(algo, dataset, output_dir.resolve())
            except NotCarriedForwardRun as exc:
                print(f"[skip] {algo}/{dataset}: {exc}")
                continue
            rows.extend(run)
            if missing:
                print(f"[warn] {algo}/{dataset}: no eval parquet for prompt ID(s) {', '.join(missing)}")
            print(f"=== {algo}/{dataset} ===")
            for row in run:
                accepted = "initial" if row["prompt_accepted"] is None else f"accepted={row['prompt_accepted']}"
                f1 = "n/a" if math.isnan(row["macro_f1"]) else f"{row['macro_f1']:.4f}"
                print(f"  step {row['step']}: {row['prompt_id']} ({accepted}) macro_f1={f1} "
                      f"d_prev={_fmt(row['macro_f1_delta_prev'])} d_initial={_fmt(row['macro_f1_delta_initial'])}")
            print(f"  initial -> final macro F1 change: {_fmt(run[-1]['macro_f1_delta_initial'])}")
        if not rows:
            raise ValueError(f"No run in {family_dir} has carried-forward (GPO/OPRO-style) logs")
        csv_path = family_dir / CSV_NAME
        pd.DataFrame(rows, columns=COLUMNS).to_csv(csv_path, index=False, float_format="%.6f")
        print(f"Saved {len(rows)} rows to {csv_path}")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
