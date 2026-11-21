"""Train prompts from a positional main YAML and native nested overrides."""
import sys
from .common import load_config_args, load_command_args


def load_training_config(config_path, argv=None):
    return load_config_args(config_path, argv)


def train(args):
    from prompt_moo.observability import recorded_run_sources

    generator, config, root = args
    context = None
    try:
        algorithm, context = generator.instantiate(config, base_dir=str(root))
        with recorded_run_sources(**config.source_paths()):
            result = algorithm.train(
                dataset=context.dataset, initial_prompt=context.initial_prompt,
                output_dir=config.config.run.output_dir,
                start_step=config.config.run.start_step,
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
                    print(f"promptmoo train: failed to stop pool: {exc}", file=sys.stderr)
    return 0


def main(argv=None):
    try:
        return train(load_command_args(argv))
    except (OSError, ValueError, KeyError) as exc:
        print(f"promptmoo train: error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
