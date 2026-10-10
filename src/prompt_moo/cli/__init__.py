"""Generate configuration, train prompts, or evaluate a saved prompt."""
import argparse
import sys

from .gen_data_config import main as dataset_main


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "gen-dataset-config":
        return dataset_main(argv[1:])
    import prompt_moo.algorithm
    from prompt_moo.config_generator import ALGORITHM_GENERATORS, get_config_generator

    from .train_eval import add_commands

    parser = argparse.ArgumentParser(prog="promptmoo", description="Generate configs, train prompts, or evaluate saved prompts.")
    commands = parser.add_subparsers(dest="command", required=True)
    add_commands(commands)
    commands.add_parser("gen-dataset-config", help="Generate dataset parameters and task losses using Morphic.")
    for name, section in (("gen-prompt-config", "prompt"), ("gen-algo-config", "algo")):
        command = commands.add_parser(name)
        algorithms = command.add_mutually_exclusive_group(required=True)
        for alias, generator in sorted(ALGORITHM_GENERATORS.items()):
            algorithms.add_argument(f"--{alias}", dest="algorithm", action="store_const", const=generator.algo_name)
        command.add_argument("--path", required=True, help="Destination YAML file.")
        command.add_argument("--overwrite", action="store_true", help="Replace an existing file.")
        command.set_defaults(section=section)
        if section == "algo":
            command.add_argument("--dataset-path", default="my_dataset.yaml")
            command.add_argument("--initial-prompt-path", default="my_initial_prompts.yaml")
    args = parser.parse_args(argv)
    try:
        if hasattr(args, "handler"):
            return args.handler(args)
        get_config_generator(args.algorithm)().generate_section(
            args.section, filepath=args.path, overwrite=args.overwrite,
            dataset_path=getattr(args, "dataset_path", "my_dataset.yaml"),
            initial_prompt_path=getattr(args, "initial_prompt_path", "my_initial_prompts.yaml"),
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0
