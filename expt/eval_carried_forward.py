"""Find GPO/OPRO carried-forward prompt IDs and evaluate each unique prompt."""
import argparse
import json
from pathlib import Path

from prompt_moo.cli import main as promptmoo_main
from prompt_moo.observability import ObservabilityManager
from prompt_moo.prompt_artifacts import prompt_artifact_path, validate_prompt_id


def carried_forward_prompts(output_dir):
    """Return a step-to-prompt timeline using the accepted artifact references."""
    output_dir = Path(output_dir).resolve()
    logs = ObservabilityManager.read_run_logs(str(output_dir))
    required = {"step", "prompt_accepted", "old_prompt_artifact", "new_prompt_artifact"}
    if logs.empty:
        raise ValueError("Run contains no optimization steps")
    missing = required.difference(logs.columns)
    if missing:
        raise ValueError(
            "Expected GPO/OPRO logs with prompt acceptance and artifact references; "
            f"missing columns: {', '.join(sorted(missing))}"
        )
    if logs["step"].duplicated().any():
        raise ValueError("Expected one row per step (GPO/OPRO), not a population ledger")
    timeline = []
    for _, row in logs.sort_values("step").iterrows():
        accepted = row["prompt_accepted"]
        if not isinstance(accepted, bool):
            raise ValueError(f"Step {row['step']}: prompt_accepted must be a boolean")
        reference = row["new_prompt_artifact" if accepted else "old_prompt_artifact"]
        if not isinstance(reference, str) or not reference:
            raise ValueError(f"Step {row['step']}: missing carried-forward prompt artifact")
        artifact = (output_dir / reference).resolve()
        if not artifact.is_relative_to(output_dir):
            raise ValueError(f"Prompt artifact is outside the run directory: {reference}")
        with artifact.open(encoding="utf-8") as stream:
            prompt_id = validate_prompt_id(json.load(stream)["prompt_id"])
        if Path(prompt_artifact_path(str(output_dir), prompt_id)).resolve() != artifact:
            raise ValueError(f"Artifact does not match prompt ID {prompt_id}: {reference}")
        timeline.append({
            "step": int(row["step"]),
            "prompt_accepted": accepted,
            "prompt_id": prompt_id,
            "prompt_artifact": reference,
        })
    return timeline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Existing GPO/OPRO run output directory")
    parser.add_argument("--config", required=True, type=Path, help="Main algorithm YAML used by promptmoo eval")
    parser.add_argument("--dry-run", action="store_true", help="Save and display selection without calling the LLM")
    args = parser.parse_args(argv)
    try:
        if not args.config.is_file():
            raise ValueError(f"Configuration file does not exist: {args.config}")
        output_dir = args.output_dir.resolve()
        timeline = carried_forward_prompts(output_dir)
        ids = list(dict.fromkeys(row["prompt_id"] for row in timeline))
        report_path = output_dir / "carried_forward_prompts.json"
        report_path.write_text(json.dumps({
            "timeline": timeline,
            "prompt_ids": ids,
            "config": str(args.config.resolve()),
            "eval_size": 250,
            "seed": 42,
        }, indent=2), encoding="utf-8")
        for row in timeline:
            print(f"Step {row['step']}: {row['prompt_id']} (accepted={row['prompt_accepted']})")
        print(f"Selection saved to: {report_path}")
        print(f"Evaluating {len(ids)} unique prompts with eval_size=250, seed=42")
        if args.dry_run:
            return 0
        return promptmoo_main([
            "eval", str(args.config.resolve()),
            "--run.output-dir", str(output_dir),
            "--eval.prompts-to-eval", json.dumps(ids),
            "--eval.eval-size", "250", "--eval.seed", "42",
        ])
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
