"""Initialize configuration, train prompts, evaluate or predict with saved prompts."""
import argparse
import sys
from importlib import import_module
from importlib.metadata import version
from typing import List, Optional, Sequence


#: Full command name -> (module, description). ``init`` commands take a subcommand.
COMMANDS = {
    "init dataset": ("init_dataset", "Generate a dataset and task-loss YAML template."),
    "init prompt": ("init_prompt", "Generate an initial-prompt YAML template."),
    "init expt": ("init_expt", "Generate an experiment (algorithm, run, eval, infer) YAML template."),
    "agents init": ("init_agents", "Install project-local agent instructions and the MOOSe skill."),
    "train": ("train", "Optimize prompts using dataset and algorithm YAML files."),
    "eval": ("eval", "Evaluate saved prompts sequentially on the same sampled test data."),
    "infer": ("infer", "Predict on CSV/parquet inputs using one saved prompt, without metrics."),
}
INIT_SUBCOMMANDS = {name.split(" ", 1)[1]: name for name in COMMANDS if name.startswith("init ")}
AGENTS_SUBCOMMANDS = {name.split(" ", 1)[1]: name for name in COMMANDS if name.startswith("agents ")}


def _init_parser() -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="moose init", description="Generate configuration templates (offline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  moose init dataset --file --path dataset.yaml
  moose init prompt --path prompts.yaml
  moose init expt --opro --path main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml

Required: one subcommand. Use moose init <subcommand> --help for its options.
""",
    )
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    for sub, name in INIT_SUBCOMMANDS.items():
        subcommands.add_parser(sub, help=COMMANDS[name][1])
    return parser


def _agents_parser() -> argparse.ArgumentParser:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="moose agents", description="Set up project-local agent guidance (offline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  moose agents init
  moose agents init --path ./my-project

Required: one subcommand. Use moose agents <subcommand> --help for its options.
""",
    )
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    for sub, name in AGENTS_SUBCOMMANDS.items():
        subcommands.add_parser(sub, help=COMMANDS[name][1])
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Dispatch command-line arguments and return the command's exit status."""
    arguments: List[str] = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) > 0 and arguments[0] in COMMANDS:
        module, _ = COMMANDS[arguments[0]]
        return import_module(f".{module}", __name__).main(arguments[1:])
    if len(arguments) > 0 and arguments[0] == "init":
        if len(arguments) > 1 and arguments[1] in INIT_SUBCOMMANDS:
            module, _ = COMMANDS[INIT_SUBCOMMANDS[arguments[1]]]
            return import_module(f".{module}", __name__).main(arguments[2:])
        _init_parser().parse_args(arguments[1:])
        return 0
    if len(arguments) > 0 and arguments[0] == "agents":
        if len(arguments) > 1 and arguments[1] in AGENTS_SUBCOMMANDS:
            module, _ = COMMANDS[AGENTS_SUBCOMMANDS[arguments[1]]]
            return import_module(f".{module}", __name__).main(arguments[2:])
        _agents_parser().parse_args(arguments[1:])
        return 0
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        prog="moose", description="Initialize configs, optimize prompts, evaluate or predict with saved prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Usage variants:
  moose <command> --help            Detailed command options and examples
  moose init <subcommand> --help    Template generation options
  moose agents <subcommand> --help  Agent setup options
  moose --version                   Installed distribution version
  moose train main.yaml --help      Algorithm-specific nested options (offline)

Examples:
  moose init expt --opro --path main.yaml
  moose agents init
  moose train main.yaml --train.steps 6
  moose eval main.yaml --eval.prompts best_macro
  moose infer --path main.yaml --id a00000 --data inputs.csv

Required: one command. Optional: -h / --help; no configuration is needed for help.
Train/eval: explicit dotted CLI values > YAML > schema defaults, without editing
files. See command help for required arguments, path rules and override examples.
Help never creates model pools or downloads datasets.
""",
    )
    if arguments == ["--version"]:
        print(f"moose {version('prompt-moose')}")
        return 0
    commands: argparse._SubParsersAction = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help=f"Generate configuration templates ({', '.join(INIT_SUBCOMMANDS)}).")
    commands.add_parser("agents", help=f"Set up project-local agent guidance ({', '.join(AGENTS_SUBCOMMANDS)}).")
    for name, (_, description) in COMMANDS.items():
        if name.startswith(("init ", "agents ")):
            continue
        commands.add_parser(name, help=description)
    parser.parse_args(arguments)
    return 0
