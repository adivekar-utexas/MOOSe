"""Help metadata layered on the native pydantic-settings argument parser."""
import argparse
from typing import Dict, List, NoReturn, Type

from morphic import Typed
from pydantic_settings import CliSettingsSource

GUIDES: Dict[str, str] = {
    "train": """Arguments:
  CONFIG is required for execution: main algorithm YAML; no default file.
  All dotted overrides are optional. Without CONFIG, only common fields appear;
  use moose train CONFIG --help for the selected algorithm's complete fields.

Resume (--resume or -resume, optional flag):
  Without it, a run.output_dir that already holds a run summary is refused
  with DirectoryContainsPreviousResultException. With it, an interrupted run
  restarts at its first unfinished (failed) step from the prompt and algorithm
  state logged by the last completed step; a completed run is skipped (exit 0)
  and a directory without a run summary starts fresh. Supported by OPRO,
  GPO, TextGrad and EmoPrompt; run.start_step is ignored when resuming.

Force decisions (--force-decisions, optional flag; temporary):
  Treats train.task_llm as a decision model (decision task predictor) even when
  LiteLLM does not list it as one, e.g. openrouter/nace-ai/drex-v2.0.

Configuration precedence:
  Explicit CLI values > main YAML values > schema defaults. Nested overrides
  replace only the selected field, preserving siblings. No environment source.
  Dataset/prompt references resolve relative to CONFIG; run.output_dir is relative
  to the working directory. Help reads only the algorithm selector, not references.
  Any *_llm value may be an LLM YAML (a single `llm` mapping) relative to CONFIG.

Examples:
  moose train main.yaml
  moose train main.yaml --train.task-llm ../llm/jev.yaml
  moose train main.yaml --train.steps 6
    --train.steps 6 replaces YAML train.steps, running 6 optimization steps
    (with the default run.start_step of 1).
  moose train main.yaml --train.task-llm.max-tokens 2048
  moose train main.yaml --run.output-dir outputs/custom
  moose train main.yaml --run.output-dir outputs/custom --resume
  moose train main.yaml --help""",
    "eval": """Arguments:
  CONFIG is required for execution: main algorithm YAML; no default file.
  Dotted options are optional. Use CONFIG --help for all algorithm fields.

Configuration precedence:
  Explicit CLI values > main YAML values > schema defaults; nested overrides
  preserve sibling fields. No environment source. run.output_dir is relative to
  the working directory. Saved run metadata reconstructs the evaluation dataset.
  Prompt IDs are six-character hashes. best_macro expands the final selection of
  OPRO/GPO/TextGrad (best_macro.yaml); final_front expands EmoPrompt's final
  Pareto front (pareto-front.yaml). Without a selection, the run's own is used.
  eval.task_llm is optional: its fields override train.task_llm; when null the
  run's saved task model is reused.
  --force-decisions (optional flag; temporary) treats eval.task_llm as a decision
  model even when LiteLLM does not list it as one; requires an explicit eval.task_llm.

Examples:
  moose eval main.yaml
  moose eval main.yaml --eval.prompts '["best_macro","a00000"]'
  moose eval main.yaml --eval.size 0.5 --eval.seed 13
  moose eval main.yaml --eval.metrics '["accuracy","mae"]'
  moose eval main.yaml --eval.task-llm.name openai/other-model
  moose eval main.yaml --run.output-dir outputs/custom
  moose eval main.yaml --eval.pareto.pareto-sample-size 5 --eval.pareto.max-sampled-combinations 10000
    evaluates every saved prompt on the run's validation set (reusing training's
    logged predictions when the task model is unchanged), samples up to 10000 groups
    of 5 from the validation Pareto front, and evaluates only the selected group on test.
    Saves validation and test hypervolume separately under evals/pareto/.""",
      "infer": """Arguments:
    CONFIG and --id are required; --data and dotted overrides are optional.
    CONFIG is the main experiment YAML, the same file train and eval take.
    ID is one saved six-character hash, not a selector. No ground truths or metrics.

Configuration precedence:
  CLI dotted overrides > YAML infer values > train.task_llm inheritance (model
  fields only) > schema defaults. No environment source. --data overrides the
  dataset infer path, then test path; explicit --data is working-directory relative.
    Dataset references are relative to CONFIG; dataset input paths to dataset YAML.
  Output is saved under run.output_dir/infer (working-directory relative).
  --force-decisions (optional flag; temporary) treats the inference task model as
  a decision model even when LiteLLM does not list it as one.

Examples:
  moose infer main.yaml --id a00000
  moose infer main.yaml --id a00000 --data inputs.csv
  moose infer main.yaml --id a00000 --infer.infer-size 0.5
  moose infer main.yaml --id a00000 --infer.task-llm.max-tokens 2048""",
    "agents init": """Arguments:
  No arguments are required. --path defaults to the current directory and must exist.
  Writes AGENTS.md and .agents/skills/prompt-moose/ with the bundled command reference.
  Identical files are left alone. --overwrite refreshes only MOOSe-generated files.
  This command is offline; it does not launch an agent or require credentials.

Examples:
  moose agents init
  moose agents init --path ./my-project --overwrite""",
    "init dataset": """Arguments:
  Exactly one of --hf / --file and --path are required.
  --overwrite is optional (false). Complete generated paths, tasks and losses.
  No config input or override precedence: CLI selects the template and destination.
  Generation is offline; existing files require --overwrite.

Examples:
  moose init dataset --file --path dataset.yaml
  moose init dataset --hf --path dataset.yaml --overwrite""",
    "init prompt": """Arguments:
  --path is required; --overwrite is optional (false). No algorithm selector.
  Edit generated task keys and input labels to match the dataset.
  No config input or override precedence: CLI selects the destination.
  Generation is offline; existing files require --overwrite.

Examples:
  moose init prompt --path prompts.yaml
  moose init prompt --path prompts.yaml --overwrite""",
    "init expt": """Arguments:
  Exactly one algorithm selector and --path are required.
  --dataset-path, --initial-prompt-path and --overwrite are optional.
  CLI reference values replace template defaults; no input YAML or environment
  settings source. References resolve relative to the generated main YAML at run
  time. --train.task-llm.api-key names an environment variable, never a secret.
  Generation is offline; existing files require --overwrite.

Examples:
  moose init expt --opro --path main.yaml
  moose init expt --gpo --path main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml --overwrite""",
}


def wants_help(arguments: List[str]) -> bool:
    return "--help" in arguments or "-h" in arguments


def show_help(*, schema: Type[Typed], command: str, description: str, usage: str) -> NoReturn:
    """Render native schema options without constructing settings or runtime objects."""
    source: CliSettingsSource = CliSettingsSource(
        schema, cli_prog_name=f"moose {command}", cli_avoid_json=True,
    )
    parser: argparse.ArgumentParser = source.root_parser
    parser.description = description
    parser.usage = usage
    parser.epilog = GUIDES[command]
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.print_help()
    raise SystemExit(0)
