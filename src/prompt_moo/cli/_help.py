"""Help metadata layered on the native pydantic-settings argument parser."""
import argparse
from typing import Dict, List, NoReturn, Type

from morphic import Typed
from pydantic_settings import CliSettingsSource


GUIDES: Dict[str, str] = {
    "train": """Arguments:
  CONFIG is required for execution: main algorithm YAML; no default file.
  All dotted overrides are optional. Without CONFIG, only common fields appear;
  use promptmoo train CONFIG --help for the selected algorithm's complete fields.

Resume (--resume or -resume, optional flag):
  Without it, a run.output_dir that already holds run_summary.json is refused
  with DirectoryContainsPreviousResultException. With it, an interrupted run
  restarts at its first unfinished (failed) step from the prompt and algorithm
  state logged by the last completed step; a completed run is skipped (exit 0)
  and a directory without run_summary.json starts fresh. Supported by OPRO,
  GPO, TextGrad and EmoPrompt; run.start_step is ignored when resuming.

Configuration precedence:
  Explicit CLI values > main YAML values > schema defaults. Nested overrides
  replace only the selected field, preserving siblings. No environment source.
  Dataset/prompt references resolve relative to CONFIG; run.output_dir is relative
  to the working directory. Help reads only the algorithm selector, not references.

Examples:
  promptmoo train main.yaml
  promptmoo train main.yaml --train.steps 6
    --train.steps 6 replaces YAML train.steps, running 6 optimization steps
    (with the default run.start_step of 1).
  promptmoo train main.yaml --train.task-llm.max-tokens 2048
  promptmoo train main.yaml --run.output-dir outputs/custom
  promptmoo train main.yaml --run.output-dir outputs/custom --resume
  promptmoo train main.yaml --help""",
    "eval": """Arguments:
  CONFIG is required for execution: main algorithm YAML; no default file.
  Dotted options are optional. Use CONFIG --help for all algorithm fields.

Configuration precedence:
  Explicit CLI values > main YAML values > schema defaults; nested overrides
  preserve sibling fields. No environment source. run.output_dir is relative to
  the working directory. Saved run metadata reconstructs the evaluation dataset.
  Prompt IDs are six-character hashes; best expands the run's final selection.

Examples:
  promptmoo eval main.yaml
  promptmoo eval main.yaml --eval.prompts-to-eval '["best","a00000"]'
  promptmoo eval main.yaml --eval.eval-size 0.5 --eval.seed 13
  promptmoo eval main.yaml --eval.eval-metrics '["accuracy","mae"]'
  promptmoo eval main.yaml --run.output-dir outputs/custom
  promptmoo eval main.yaml --eval.pareto.pareto-size 5 --eval.pareto.max-sampled-combinations 1000
    evaluates every saved prompt (scores cached under evals/), samples up to
    1000 groups of 5 and saves their hypervolumes under evals/pareto/.""",
    "infer": """Arguments:
  --path and --id are required; --data and dotted overrides are optional.
  ID is one saved six-character hash, not best. No ground truths or metrics.

Configuration precedence:
  CLI dotted overrides > YAML infer values > train.task_llm inheritance (model
  fields only) > schema defaults. No environment source. --data overrides the
  dataset infer path, then test path; explicit --data is working-directory relative.
  Dataset references are relative to --path; dataset input paths to dataset YAML.
  Output is saved under run.output_dir/infer (working-directory relative).

Examples:
  promptmoo infer --path main.yaml --id a00000
  promptmoo infer --path main.yaml --id a00000 --data inputs.csv
  promptmoo infer --path main.yaml --id a00000 --infer.infer-size 0.5
  promptmoo infer --path main.yaml --id a00000 --infer.task-llm.max-tokens 2048""",
    "export-prompt": """Arguments:
  --cfg-path, --ids and --location are required. --overwrite is optional (false).
  IDs are saved six-character hashes or best; best expands final selection.
  Selected prompts must share rendering fields and task names.
  Config supplies run.output_dir (working-directory relative); CLI does not edit
  the YAML. Existing destinations are refused unless --overwrite is supplied.
  There are no dotted configuration overrides or environment settings sources.

Examples:
  promptmoo export-prompt --cfg-path main.yaml --ids best --location prompts.yaml
  promptmoo export-prompt --cfg-path main.yaml --ids '["a00000","a00001"]' --location prompts.yaml --overwrite""",
    "gen-dataset-cfg": """Arguments:
  Exactly one of --hf / --file and --path are required.
  --overwrite is optional (false). Complete generated paths, tasks and losses.
  No config input or override precedence: CLI selects the template and destination.
  Generation is offline; existing files require --overwrite.

Examples:
  promptmoo gen-dataset-cfg --file --path dataset.yaml
  promptmoo gen-dataset-cfg --hf --path dataset.yaml --overwrite""",
    "gen-prompt-cfg": """Arguments:
  --path is required; --overwrite is optional (false). No algorithm selector.
  Edit generated task keys and input labels to match the dataset.
  No config input or override precedence: CLI selects the destination.
  Generation is offline; existing files require --overwrite.

Examples:
  promptmoo gen-prompt-cfg --path prompts.yaml
  promptmoo gen-prompt-cfg --path prompts.yaml --overwrite""",
    "gen-algo-cfg": """Arguments:
  Exactly one algorithm selector and --path are required.
  --dataset-path, --initial-prompt-path and --overwrite are optional.
  CLI reference values replace template defaults; no input YAML or environment
  settings source. References resolve relative to the generated main YAML at run
  time. --train.task-llm.api-key names an environment variable, never a secret.
  Generation is offline; existing files require --overwrite.

Examples:
  promptmoo gen-algo-cfg --opro --path main.yaml
  promptmoo gen-algo-cfg --gpo --path main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml --overwrite""",
}


def wants_help(arguments: List[str]) -> bool:
    return "--help" in arguments or "-h" in arguments


def show_help(*, schema: Type[Typed], command: str, description: str, usage: str) -> NoReturn:
    """Render native schema options without constructing settings or runtime objects."""
    source: CliSettingsSource = CliSettingsSource(
        schema, cli_prog_name=f"promptmoo {command}", cli_avoid_json=True,
    )
    parser: argparse.ArgumentParser = source.root_parser
    parser.description = description
    parser.usage = usage
    parser.epilog = GUIDES[command]
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.print_help()
    raise SystemExit(0)
