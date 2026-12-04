"""Train prompts from a positional main YAML and native nested overrides."""
import sys

from .common import (
    force_task_decisions,
    load_command_args,
    load_config_args,
    split_force_decisions_flag,
)

#: Spellings of the resume flag; ``-resume`` is accepted alongside ``--resume``.
RESUME_FLAGS = ("--resume", "-resume")


def load_training_config(config_path, argv=None):
    return load_config_args(config_path, argv)


def split_resume_flag(argv):
    """Remove the resume flag from ``argv``; return (remaining arguments, resume)."""
    remaining = [arg for arg in argv if arg not in RESUME_FLAGS]
    return remaining, len(remaining) != len(argv)


def train(args, *, resume=False, force_decisions=False):
    """Run training; ``resume`` restarts an interrupted run in ``run.output_dir``.

    ``force_decisions`` routes ``train.task_llm`` through the decision predictor.

    Raises:
        DirectoryContainsPreviousResultException: ``run.output_dir`` already holds
            a ``run_summary.json`` and ``resume`` is False.
    """
    from prompt_moose.observability import recorded_run_sources
    from prompt_moose.resume import check_output_dir

    generator, config, root = args
    output_dir = config.config.run.output_dir
    # Checked before building datasets or model pools.
    if check_output_dir(output_dir, resume=resume) == "complete":
        print(f"moose train: {output_dir} already holds a completed run; nothing to resume.",
              file=sys.stderr)
        return 0
    if force_decisions:
        force_task_decisions(config.config.train.task_llm)
    context = None
    try:
        algorithm, context = generator.instantiate(config, base_dir=str(root))
        with recorded_run_sources(**config.source_paths()):
            result = algorithm.train(
                dataset=context.dataset, initial_prompt=context.initial_prompt,
                output_dir=output_dir,
                start_step=config.config.run.start_step,
                resume=resume,
            )
        print(result["output_dir"])
    finally:
        if context is not None:
            seen = set()
            for pool in context.llms.values():
                if id(pool) in seen:
                    continue
                seen.add(id(pool))
                try:
                    pool.stop()
                except Exception as exc:
                    print(f"moose train: failed to stop pool: {exc}", file=sys.stderr)
    return 0


def main(argv=None):
    from prompt_moose.exceptions import DirectoryContainsPreviousResultException

    arguments, resume = split_resume_flag(list(sys.argv[1:] if argv is None else argv))
    arguments, force_decisions = split_force_decisions_flag(arguments)
    try:
        return train(load_command_args(arguments), resume=resume, force_decisions=force_decisions)
    except DirectoryContainsPreviousResultException as exc:
        print(f"moose train: error: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except (OSError, ValueError, KeyError) as exc:
        print(f"moose train: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
