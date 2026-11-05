"""Generate configuration, train prompts, or evaluate a saved prompt."""
import argparse
import sys

from importlib import import_module


COMMANDS = {
    "train": ("train", "Optimize prompts using dataset and algorithm YAML files."),
    "eval": ("eval", "Evaluate saved prompts sequentially on the same sampled test data."),
    "infer": ("infer", "Predict on CSV/parquet inputs using one saved prompt, without metrics."),
    "export-prompt": ("export_prompt", "Export saved prompts as one reusable prompt configuration YAML."),
    "gen-dataset-cfg": ("gen_data_config", "Generate dataset parameters and task losses using Morphic."),
    "gen-prompt-cfg": ("gen_prompt_config", "Generate an initial-prompt YAML template."),
    "gen-algo-cfg": ("gen_algo_config", "Generate an algorithm and run YAML template."),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in COMMANDS:
        module, _ = COMMANDS[argv[0]]
        return import_module(f".{module}", __name__).main(argv[1:])
    parser = argparse.ArgumentParser(
        prog="promptmoo", description="Generate configs, optimize prompts, evaluate or predict with saved prompts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Usage variants:
  promptmoo <command> --help           Detailed command options and examples
  promptmoo train main.yaml --help     Algorithm-specific nested options (offline)

Examples:
  promptmoo gen-algo-cfg --opro --path main.yaml
  promptmoo train main.yaml --train.steps 6
  promptmoo eval main.yaml --eval.prompts-to-eval best
  promptmoo infer --path main.yaml --id a00000 --data inputs.csv

Required: one command. Optional: -h / --help; no configuration is needed for help.
Train/eval: explicit dotted CLI values > YAML > schema defaults, without editing
files. See command help for required arguments, path rules and override examples.
Help never creates model pools or downloads datasets.
""",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, (_, description) in COMMANDS.items():
        commands.add_parser(name, help=description)
    parser.parse_args(argv)
    return 0
