"""Initialize configuration, train prompts, evaluate or predict with saved prompts."""
import argparse
import sys

from importlib import import_module


#: Full command name -> (module, description). ``init`` commands take a subcommand.
COMMANDS = {
    "init dataset": ("init_dataset", "Generate a dataset and task-loss YAML template."),
    "init prompt": ("init_prompt", "Generate an initial-prompt YAML template."),
    "init expt": ("init_expt", "Generate an experiment (algorithm, run, eval, infer) YAML template."),
    "train": ("train", "Optimize prompts using dataset and algorithm YAML files."),
    "eval": ("eval", "Evaluate saved prompts sequentially on the same sampled test data."),
    "infer": ("infer", "Predict on CSV/parquet inputs using one saved prompt, without metrics."),
}
INIT_SUBCOMMANDS = {name.split(" ", 1)[1]: name for name in COMMANDS if name.startswith("init ")}


def _init_parser():
    parser = argparse.ArgumentParser(
        prog="promptmoo init", description="Generate configuration YAML templates (offline).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  promptmoo init dataset --file --path dataset.yaml
  promptmoo init prompt --path prompts.yaml
  promptmoo init expt --opro --path main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml

Required: one subcommand. Use promptmoo init <subcommand> --help for its options.
""",
    )
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    for sub, name in INIT_SUBCOMMANDS.items():
        subcommands.add_parser(sub, help=COMMANDS[name][1])
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in COMMANDS:
        module, _ = COMMANDS[argv[0]]
        return import_module(f".{module}", __name__).main(argv[1:])
    if argv and argv[0] == "init":
        if len(argv) > 1 and argv[1] in INIT_SUBCOMMANDS:
            module, _ = COMMANDS[INIT_SUBCOMMANDS[argv[1]]]
            return import_module(f".{module}", __name__).main(argv[2:])
        _init_parser().parse_args(argv[1:])
        return 0
    parser = argparse.ArgumentParser(
        prog="promptmoo", description="Initialize configs, optimize prompts, evaluate or predict with saved prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Usage variants:
  promptmoo <command> --help           Detailed command options and examples
  promptmoo init <subcommand> --help   Template options (dataset, prompt, expt)
  promptmoo train main.yaml --help     Algorithm-specific nested options (offline)

Examples:
  promptmoo init expt --opro --path main.yaml
  promptmoo train main.yaml --train.steps 6
  promptmoo eval main.yaml --eval.prompts-to-eval best_macro
  promptmoo infer --path main.yaml --id a00000 --data inputs.csv

Required: one command. Optional: -h / --help; no configuration is needed for help.
Train/eval: explicit dotted CLI values > YAML > schema defaults, without editing
files. See command help for required arguments, path rules and override examples.
Help never creates model pools or downloads datasets.
""",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Generate dataset, prompt or experiment YAML templates (subcommands: "
                                     + ", ".join(INIT_SUBCOMMANDS) + ").")
    for name, (_, description) in COMMANDS.items():
        if not name.startswith("init "):
            commands.add_parser(name, help=description)
    parser.parse_args(argv)
    return 0
