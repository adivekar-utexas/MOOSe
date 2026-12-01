"""Evaluate unique surviving rank-0 IDs after training, then the final ensemble."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
from morphic import validate

from prompt_moo.cli import main as promptmoo_main
from prompt_moo.cli.common import EvalArgs
from prompt_moo.prompt_artifacts import (FINAL_FRONT, PARETO_FRONT_FILE, load_yaml, prompt_artifact_path,
                                         read_saved_prompt, validate_prompt_id)


@validate
def step_prompt_ids(output_dir: Path, steps: int) -> Dict[str, List[str]]:
    """Resolve baseline and completed-step fronts from snapshot artifact references.

    Args:
        output_dir: Existing training run directory.
        steps: Last required optimization step (baseline step zero is included).

    Returns:
        Ordered step-to-unique-content-ID mapping, excluding discarded children.

    Raises:
        ValueError: If snapshots or referenced artifacts are malformed or unsafe.
    """
    if steps < 1:
        raise ValueError(f"Expected positive steps, received {steps}")
    output_dir = output_dir.resolve()
    timeline: Dict[str, List[str]] = {}
    for step in range(steps + 1):
        snapshot: Path = output_dir / "pareto_fronts" / f"pareto_front_{step}.parquet"
        frame: pd.DataFrame = pd.read_parquet(snapshot)
        required: set = {"step", "rank", "survived", "prompt_artifact", "member_id"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{snapshot}: missing columns {sorted(required.difference(frame.columns))}")
        if frame.empty or not frame["step"].eq(step).all() or frame["member_id"].duplicated().any():
            raise ValueError(f"{snapshot}: expected nonempty, unique member rows for step {step}")
        if frame["survived"].isna().any() or not frame["survived"].isin([True, False]).all():
            raise ValueError(f"{snapshot}: survived must contain boolean values")
        # Snapshot ranks cover survivors plus discarded children. NSGA-II truncates
        # whole fronts before crowding trimming, so survivor rank zero is retained.
        front: pd.DataFrame = frame.loc[frame["survived"].eq(True) & frame["rank"].eq(0)]
        if front.empty:
            raise ValueError(f"{snapshot}: no surviving rank-0 members")
        prompt_ids: List[str] = []
        for reference in front["prompt_artifact"]:
            reference: str
            if not isinstance(reference, str) or len(reference) == 0:
                raise ValueError(f"{snapshot}: invalid prompt artifact {reference!r}")
            artifact: Path = (output_dir / reference).resolve()
            if not artifact.is_relative_to(output_dir):
                raise ValueError(f"{snapshot}: artifact outside run directory: {reference}")
            prompt_id: str = validate_prompt_id(read_saved_prompt(artifact)["prompt_id"])
            if prompt_artifact_path(output_dir, prompt_id).resolve() != artifact:
                raise ValueError(f"Artifact does not match prompt ID {prompt_id}: {reference}")
            prompt_ids.append(prompt_id)
        timeline[str(step)] = list(dict.fromkeys(prompt_ids))
    return timeline


def _evidence_metrics(path: Path) -> Dict[str, Optional[float]]:
    frame: pd.DataFrame = pd.read_parquet(path)
    if frame.empty:
        raise ValueError(f"Expected evaluation rows in {path}")
    tasks: List[str] = [column.removeprefix("gt_") for column in frame.columns if column.startswith("gt_")]
    scores: Dict[str, Optional[float]] = {}
    for task in tasks:
        column: str = f"{task}_accuracy"
        values: pd.Series = frame[column].drop_duplicates()
        if len(values) != 1:
            raise ValueError(f"Expected one persisted accuracy in {path}, received {values.tolist()}")
        scores[column] = None if pd.isna(values.iloc[0]) else float(values.iloc[0])
    if len(scores) == 0:
        raise ValueError(f"No task metrics found in {path}")
    return scores


def _write_summary(output_dir: Path, timeline: Dict[str, List[str]]) -> None:
    rows: List[Dict[str, Any]] = []
    for step, prompt_ids in timeline.items():
        step: str
        prompt_ids: List[str]
        for prompt_id in prompt_ids:
            path: Path = output_dir / "evals" / f"eval_prompt_id_{prompt_id}.parquet"
            rows.append({"step": step, "selection": "historical_front_member", "prompt_id": prompt_id,
                         "path": str(path), **_evidence_metrics(path)})
    manifest: Dict[str, Any] = load_yaml(output_dir / PARETO_FRONT_FILE)
    final_step: int = manifest["step"]
    ensemble_path: Path = output_dir / f"eval_step_{final_step}.parquet"
    rows.append({"step": str(final_step), "selection": "final_ensemble", "prompt_id": FINAL_FRONT,
                 "path": str(ensemble_path), **_evidence_metrics(ensemble_path)})
    for index, member in enumerate(manifest["members"]):
        index: int
        member: Dict[str, Any]
        member_path: Path = output_dir / "pareto_front_evals" / f"eval_step_{final_step}_prompt_{index}.parquet"
        rows.append({"step": str(final_step), "selection": "final_ensemble_member", "prompt_id": member["prompt_id"],
                     "path": str(member_path), **_evidence_metrics(member_path)})
    summary: pd.DataFrame = pd.DataFrame(rows)
    summary.to_csv(output_dir / "step_evaluation_summary.csv", index=False)
    with (output_dir / "step_evaluation_results.json").open("w", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
    print(summary.to_string(index=False))


@validate
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run post-training CLI evaluations or write the selection map only.

    Args:
        argv: CLI arguments; None reads process arguments.

    Returns:
        Zero after all requested artifacts have been persisted.

    Raises:
        ValueError: For invalid sampling settings or failed CLI evaluation.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--eval-size", default="100", help="Count, fraction, or null for full configured test split")
    parser.add_argument("--map-only", action="store_true", help="Offline: write IDs only; never invoke models")
    args: argparse.Namespace = parser.parse_args(argv)
    settings: EvalArgs = EvalArgs(eval_size=None if args.eval_size == "null" else float(args.eval_size))
    output_dir: Path = args.output_dir.resolve()
    timeline: Dict[str, List[str]] = step_prompt_ids(output_dir, args.steps)
    prompt_ids: List[str] = list(dict.fromkeys(prompt_id for ids in timeline.values() for prompt_id in ids))
    report: Dict[str, Any] = {"step_prompt_ids": timeline, "unique_prompt_ids": prompt_ids,
                              "eval_size": settings.eval_size, "seed": settings.seed,
                              "metrics": settings.eval_metrics, "historical_evaluation": "individual_members_only"}
    with (output_dir / "step_prompt_ids.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    if args.map_only:
        return 0
    common: List[str] = [str(args.config.resolve()), "--run.output-dir", str(output_dir),
                         "--eval.eval-size", args.eval_size, "--eval.seed", str(settings.seed),
                         "--eval.eval-metrics", "accuracy"]
    for selection in (prompt_ids, [FINAL_FRONT]):
        selection: List[str]
        result: int = promptmoo_main(["eval", *common, "--eval.prompts-to-eval", json.dumps(selection)])
        if result != 0:
            raise ValueError(f"promptmoo eval failed with exit code {result}")
    _write_summary(output_dir, timeline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
