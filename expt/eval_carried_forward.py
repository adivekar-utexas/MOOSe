"""Map GPO/OPRO carried-forward prompts to steps and optionally evaluate them."""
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


def evaluated_prompt_ids(output_dir):
    """Return saved prompt IDs that have standalone evaluation parquet evidence."""
    output_dir = Path(output_dir).resolve()
    eval_dir = output_dir / "evals"
    prefix = "eval_prompt_id_"
    suffix = ".parquet"
    ids = []
    for path in sorted(eval_dir.glob(f"{prefix}*{suffix}")):
        ident = path.name[len(prefix):-len(suffix)]
        try:
            validate_prompt_id(ident)
        except ValueError:
            continue
        ids.append(ident)
    return list(dict.fromkeys(ids))


def evaluated_timeline(timeline, evaluated_ids):
    """Filter a step timeline to prompts with standalone evaluation evidence."""
    allowed = set(evaluated_ids)
    filtered = [dict(row, evaluated=True) for row in timeline if row["prompt_id"] in allowed]
    prompt_ids = list(dict.fromkeys(row["prompt_id"] for row in filtered))
    return filtered, prompt_ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="Existing GPO/OPRO run output directory")
    parser.add_argument("--config", type=Path, help="Main algorithm YAML used by promptmoo eval")
    parser.add_argument("--map-only", action="store_true", help="Generate JSON only; do not call the eval command")
    parser.add_argument("--dry-run", action="store_true", help="Alias for --map-only")
    args = parser.parse_args(argv)
    try:
        output_dir = args.output_dir.resolve()
        timeline = carried_forward_prompts(output_dir)
        report_path = output_dir / "carried_forward_prompts.json"
        map_only = args.map_only or args.dry_run

        if map_only:
            existing_ids = evaluated_prompt_ids(output_dir)
            filtered_timeline, ids = evaluated_timeline(timeline, existing_ids)
            if set(ids) != set(existing_ids).intersection(row["prompt_id"] for row in timeline):
                raise AssertionError("The JSON mapping contains a prompt without carried-step evidence")
            report = {
                "timeline": filtered_timeline,
                "prompt_ids": ids,
                "evaluated_prompt_ids": ids,
                "config": str(args.config.resolve()) if args.config is not None else None,
                "eval_size": None,
                "seed": None,
                "map_only": True,
            }
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            for row in filtered_timeline:
                print(f"Step {row['step']}: {row['prompt_id']} "
                      f"(accepted={row['prompt_accepted']}, evaluated=true)")
            print(f"Selection saved to: {report_path}")
            print(f"Mapped {len(ids)} prompts with existing evaluation evidence")
            return 0

        if args.config is None:
            raise ValueError("--config is required unless --map-only or --dry-run is supplied")
        if not args.config.is_file():
            raise ValueError(f"Configuration file does not exist: {args.config}")

        ids = list(dict.fromkeys(row["prompt_id"] for row in timeline))
        print(f"Evaluating {len(ids)} unique prompts with eval_size=250, seed=42")
        result = promptmoo_main([
            "eval", str(args.config.resolve()),
            "--run.output-dir", str(output_dir),
            "--eval.prompts-to-eval", json.dumps(ids),
            "--eval.eval-size", "250", "--eval.seed", "42",
        ])
        actual_ids = evaluated_prompt_ids(output_dir)
        missing_ids = [prompt_id for prompt_id in ids if prompt_id not in actual_ids]
        if missing_ids:
            raise AssertionError(
                "Evaluation completed, but no evaluation parquet exists for prompt ID(s): "
                + ", ".join(missing_ids)
            )
        report = {
            "timeline": [dict(row, evaluated=row["prompt_id"] in actual_ids) for row in timeline],
            "prompt_ids": ids,
            "evaluated_prompt_ids": [prompt_id for prompt_id in ids if prompt_id in actual_ids],
            "config": str(args.config.resolve()),
            "eval_size": 250,
            "seed": 42,
            "map_only": False,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for row in timeline:
            print(f"Step {row['step']}: {row['prompt_id']} "
                  f"(accepted={row['prompt_accepted']}, evaluated=true)")
        print(f"Selection saved to: {report_path}")
        return result
    except (OSError, ValueError, KeyError, AssertionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
