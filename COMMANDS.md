# PromptMOO — Command Reference

All commands and their usage (v0.1.0). Usage examples below retain the
original CLI spellings; Morphic help uses typed metavariables (`str`, `int`,
`list[int]`, `list[str]`, and nullable types) instead of uppercase placeholders.
`train` additionally accepts `--initial-prompt` for `--algo.initial_prompt`;
`eval` additionally accepts `--prompt-ids` for `--ids` / `--id`. The value `best`
expands to the final training selection saved in `best_prompt.json` (the entire
final Pareto front for EmoPrompt). Overlapping IDs are evaluated only once.
Space-separated
ID lists and space/comma/YAML/JSON metric lists remain supported.
Algorithm-generation path options also accept underscore spellings
(`--dataset_path`, `--initial_prompt_path`).

## Entry points

The package registers one console script:

```powershell
promptmoo <command> [options]
```

When running from source without reinstalling, the equivalent is:

```powershell
python -m prompt_moo <command> [options]
```

All examples below use `python -m prompt_moo`; substitute `promptmoo` if the
package is installed. Windows PowerShell is assumed (no `&&` chaining).

## Command overview

| Command | Purpose |
|---|---|
| `gen-dataset-cfg` | Generate a dataset + task-losses YAML template (`--hf` or `--file`) |
| `gen-prompt-cfg` | Generate an algorithm-independent prompt library |
| `gen-algo-cfg` | Generate an algorithm + run YAML template for a given algorithm |
| `train` | Optimize prompts using a dataset YAML and an algorithm YAML |
| `eval` | Evaluate saved prompts from a previous run |

Generation commands make no dataset downloads and no LLM calls. Files are
never replaced unless `--overwrite` is supplied.

All five commands use Morphic `Typed.parse_cli_args` schemas. Required flags
remain required; CLI values take precedence. Like the dataset command,
Morphic constructor defaults take precedence over environment values for
optional fields. Command schemas use isolated `PROMPTMOO_TRAIN_`,
`PROMPTMOO_EVAL_`, `PROMPTMOO_GEN_PROMPT_`, `PROMPTMOO_GEN_ALGO_`, and
`PROMPTMOO_GEN_DATASET_` prefixes; do not rely on environment variables to
replace command flags. Runtime model/API-key environment handling is unchanged.

---

## `promptmoo --help`

```
usage: promptmoo [-h]
                 {train,eval,gen-dataset-cfg,gen-prompt-cfg,gen-algo-cfg}
                 ...

Generate configs, train prompts, or evaluate saved prompts.

positional arguments:
  {train,eval,gen-dataset-cfg,gen-prompt-cfg,gen-algo-cfg}
    train               Optimize prompts using dataset and algorithm YAML files.
    eval                Evaluate saved prompts sequentially on the same sampled test data.
    gen-dataset-cfg  Generate dataset parameters and task losses using Morphic.
    gen-prompt-cfg   Generate an initial-prompt YAML template.
    gen-algo-cfg     Generate an algorithm and run YAML template.

options:
  -h, --help            show this help message and exit
```

---

## `gen-dataset-cfg`

```
usage: promptmoo gen-dataset-cfg [-h] [--hf | --no-hf] [--file | --no-file]
                                    --path str [--overwrite | --no-overwrite]
```

| Option | Meaning |
|---|---|
| `--hf` | Generate a Hugging Face dataset template |
| `--file` | Generate a local CSV/Parquet dataset template |
| `--path str` | **Required.** Destination YAML file |
| `--overwrite` | Replace an existing file (default: refuse) |

Exactly one of `--hf` / `--file` must be given.

### Examples

```powershell
# Hugging Face dataset template
python -m prompt_moo gen-dataset-cfg --hf --path=expt/configs/my_dataset.yaml

# Local CSV/Parquet dataset template
python -m prompt_moo gen-dataset-cfg --file --path=expt/configs/my_local_dataset.yaml

# Regenerate an existing template
python -m prompt_moo gen-dataset-cfg --hf --path=expt/configs/my_dataset.yaml --overwrite
```

The output YAML contains a `dataset:` section (mode, input columns, setup,
task metadata, split sizes) and a `task_losses:` section. Edit `hf_id`,
`gt_col`, `output_spec`, `mappings`, and `loss` to match your data.

---

## `gen-prompt-cfg`

```
usage: promptmoo gen-prompt-cfg [-h] --path PATH [--overwrite]
```

| Option | Meaning |
|---|---|
| `--path PATH` | **Required.** Destination YAML file |
| `--overwrite` | Replace an existing file |

Prompt generation is algorithm-independent and accepts no algorithm selector.
The old `gen-*-config` command names have been removed; use `gen-*-cfg`.

### Examples

```powershell
python -m prompt_moo gen-prompt-cfg --path=expt/configs/my_initial_prompts.yaml
```

The output YAML contains the `prompt:` section (prefix, skeleton,
evaluation directive, mappings, output formats, input column labels, and
initial instructions). Edit task keys and input labels to match the dataset.
Only instructions vary within a file; all IDs share the other rendering fields:

```yaml
prompt:
  prefix: ""
  skeleton: ""
  initial_instruction:
    0:
      target: "Classify the input."
    1:
      target: "Classify the input using its full context."
```

Keep the other generated prompt fields. A different prefix or skeleton requires
a different prompt config file. IDs are nonnegative integers, not list indexes;
default selection uses file insertion order, not numeric sorting.

In the algorithm YAML, `algorithm.cfg_prompt_ids: [1]` selects ID 1.
OPRO/GPO/TextGrad require exactly one ID and default to the first entry.
EmoPrompt defaults to the first `min(available, seed_population_size)` entries,
and the selected count must equal `seed_population_size` exactly. Missing or
excess seeds raise an error; prompts are not repeated automatically. Explicit
IDs retain their supplied order and must exist and be unique.

---

## `gen-algo-cfg`

```
usage: promptmoo gen-algo-cfg [-h]
                                 (--emo_prompt | --emoprompt | --gpo | --opro | --text-g | --textgrad)
                                 --path PATH [--overwrite]
                                 [--dataset-path DATASET_PATH]
                                 [--initial-prompt-path INITIAL_PROMPT_PATH]
```

| Option | Meaning |
|---|---|
| `--opro` / `--gpo` / `--textgrad` (`--text-g`) / `--emoprompt` (`--emo_prompt`) | Algorithm template to generate (exactly one required) |
| `--path PATH` | **Required.** Destination YAML file |
| `--overwrite` | Replace an existing file |
| `--dataset-path DATASET_PATH` | Dataset YAML reference to write into the template (default: `my_dataset.yaml`) |
| `--initial-prompt-path INITIAL_PROMPT_PATH` | Prompt YAML reference to write into the template (default: `my_initial_prompts.yaml`) |

### Examples

```powershell
python -m prompt_moo gen-algo-cfg --textgrad --path=expt/configs/my_algo_params.yaml --dataset-path=my_dataset.yaml --initial-prompt-path=my_initial_prompts.yaml

# With explicit config folder layout
python -m prompt_moo gen-algo-cfg --opro `
    --path=expt/configs/my_algo_params.yaml `
    --dataset-path=my_dataset.yaml `
    --initial-prompt-path=my_initial_prompts.yaml
```

The output YAML contains `algorithm:` (algorithm name, steps, batch sizes,
per-role LLM settings such as `task_llm` / `optimizer_llm`, and file
references) and `run:` (run name, output dir, verbosity, overwrite).
Before running, complete `name`, `api_key_name`, `api_base`, and optional
limits for each LLM role. `api_key_name` is the **name of an environment
variable** holding the key — never inline the secret.

---

## `train`

```
usage: promptmoo train [-h] --algo ALGO [--dataset DATASET]
                       [--algo.initial_prompt INITIAL_PROMPT] [--cfg-prompt-ids IDS ...]
                       [--output-dir OUTPUT_DIR] [--start-step START_STEP]
                       [--verbosity VERBOSITY]
```

| Option | Meaning |
|---|---|
| `--dataset DATASET` | Optional override for `algorithm.dataset`; must have `dataset:` and `task_losses:` sections |
| `--algo ALGO` | **Required.** Algorithm YAML (must have `algorithm.name`) |
| `--algo.initial_prompt INITIAL_PROMPT` | Prompt section YAML **or** saved prompt JSON artifact. Resolved relative to the current directory; if omitted, the algorithm YAML's `initial_prompt` reference is used (resolved relative to the algorithm file) |
| `--cfg-prompt-ids IDS ...` | Override `algorithm.cfg_prompt_ids`; accepts `0 2`, `0,2`, or `[0,2]` |
| `--output-dir OUTPUT_DIR` | Overrides `run.output_dir` (default: `outputs/<run.name>`) |
| `--start-step START_STEP` | Positive integer; resume/crash recovery (`1` = fresh run) |
| `--verbosity VERBOSITY` | Nonnegative integer logging detail (config comments: 0..3, `>=3` suppresses litellm noise) |

Stored dataset, task-losses, and prompt config references resolve relative to
the algorithm YAML. Dataset data paths resolve relative to the dataset YAML.
CLI dataset/prompt path overrides resolve relative to the working directory.
CLI instruction IDs override the algorithm file's selection. For example:

```powershell
promptmoo train --algo "configs\algorithm.yaml" --cfg-prompt-ids 1 --output-dir "outputs\run"
```

On success the command prints the run's output directory.

### Examples

```powershell
# Set the API key env var named by api_key_name in the algo YAML (e.g. AG0)
$env:AG0 = "your-api-key"

# Minimal run: dataset and prompt references come from the algorithm file
python -m prompt_moo train --algo expt/configs/algo_params.yaml --output-dir outputs/my_run

# Override the initial prompt and output location from the command line
python -m prompt_moo train `
    --dataset "expt/configs/dataset.yaml" `
    --algo "expt/configs/algo_params.yaml" `
    --algo.initial_prompt "expt/configs/initial_prompts.yaml" `
    --output-dir "outputs/my_run"

# Resume a crashed run from step 4, quieter logging
python -m prompt_moo train `
    --dataset expt/configs/dataset.yaml `
    --algo expt/configs/algo_params.yaml `
    --start-step 4 --verbosity 1
```

---

## `eval`

```
usage: promptmoo eval [-h] --config-path CONFIG_PATH --ids PROMPT_IDS [PROMPT_IDS ...]
                      [--metrics METRICS [METRICS ...]]
                      [--eval-size EVAL_SIZE] [--seed SEED]
                      [--verbosity VERBOSITY]
```

| Option | Meaning |
|---|---|
| `--config-path CONFIG_PATH` | **Required.** Algorithm parameters YAML containing `run.output_dir`. The output directory must contain `run_summary.json` and saved prompts under `prompts/`. Relative output paths resolve from the current working directory, matching training. |
| `--ids ...` (alias `--id ...`) | **Required.** One or more prompt IDs saved by the run (e.g. `0 1 5`) |
| `--metrics ...` | Metric names separated by spaces/commas, or bracket syntax `'[accuracy,mae]'` (default: `accuracy`) |
| `--eval-size EVAL_SIZE` | Positive fraction `<= 1` (floored, minimum 1 sample) or an integral sample count; default: full test split |
| `--seed SEED` | Deterministic test-sampling seed (default: `42`) |
| `--verbosity VERBOSITY` | Nonnegative integer (default: `1`) |

`--config-path` replaces the former evaluation `--dir` and `--file` options. Evaluation reads `run.output_dir`
from the algorithm YAML, then loads `<output_dir>/run_summary.json` and
`<output_dir>/prompts/`. Ensure the YAML records the actual training output
directory, including any `train --output-dir` override.

All prompt IDs are evaluated sequentially on the **same** sampled test data.
The run summary must contain a reconstructable dataset (`evaluation_settings.dataset`).
The command prints one aligned table with a row per prompt ID and task:
`ID | Task | <metric> | Direction | ... | FilePath`. Each requested metric adds
its value and maximize/minimize direction columns, in the requested order.
Values retain metric-specific formatting (for example, accuracy as a percentage);
metrics without valid predictions display `N/A`. `FilePath` identifies the saved
Parquet evaluation artifact for that prompt ID. The table is also printed with
`--verbosity 0`; verbosity still controls prediction logging.

### Examples

```powershell
# Evaluate prompts 0 and 1 from a run on 25% of the test split
python -m prompt_moo eval --config-path expt\configs\algo_params.yaml --ids 0 1 --eval-size 0.25 --seed 42

# Evaluate on a fixed number of samples with explicit metrics
python -m prompt_moo eval --config-path expt\configs\algo_params.yaml --ids 0 1 2 --metrics accuracy mae --eval-size 100

# Bracket metric syntax is also accepted
python -m prompt_moo eval --config-path expt\configs\algo_params.yaml --ids 0 --metrics "[accuracy,mae]"
```

---

## End-to-end workflow

```powershell
# 1. Generate the three config templates (never overwrites existing files)
python -m prompt_moo gen-dataset-cfg --hf --path=expt/configs/my_dataset.yaml
python -m prompt_moo gen-prompt-cfg --path=expt/configs/my_initial_prompts.yaml
python -m prompt_moo gen-algo-cfg --opro `
    --path=expt/configs/my_algo_params.yaml `
    --dataset-path=my_dataset.yaml `
    --initial-prompt-path=my_initial_prompts.yaml

# 2. Edit the YAMLs: dataset id/columns/task, prompt instructions,
#    and per-role LLM settings (name, api_key_name, api_base, reasoning, ...)

# 3. Export the key(s) referenced by api_key_name, then train
$env:AG0 = "your-api-key"
python -m prompt_moo train --algo expt/configs/my_algo_params.yaml

# 4. Evaluate the saved prompts
python -m prompt_moo eval --config-path expt\configs\my_algo_params.yaml --ids 0 1 --metrics accuracy --eval-size 0.25 --seed 42
```

## Notes

- Algorithm selectors across the `gen-*` commands: `--opro`, `--gpo`,
  `--textgrad` (alias `--text-g`), `--emoprompt` (alias `--emo_prompt`).
- Generation is safe and offline: no downloads, no LLM calls, no overwrite
  without `--overwrite`.
- `train --start-step` is the crash-recovery knob: `1` starts fresh; a later
  step resumes where it left off.
- `eval --eval-size` accepts either a fraction (`0.25` → 25% of the test
  split, at least 1 row) or an integer row count (`100`).
- Secrets belong in environment variables only; YAML files store the
  **variable name** (`api_key_name`, `hf_api_key`).

### Evaluate the final training selection

```powershell
promptmoo eval --config-path "expt\configs\algo_params.yaml" --ids best 0 1 --metrics accuracy mae --eval-size 0.25 --seed 42
```

`best` means the final result selected by training, not a new ranking by test
metrics. For EmoPrompt it expands to every member of the final Pareto front;
each member is evaluated individually, not as an ensemble. Numeric IDs and
`best` can be mixed; each unique ID is evaluated once on the same sampled data.

Completed training writes `best_prompt.json` at the run root using the reusable
prompt configuration shape: one `prompt` block with shared rendering fields and
`initial_instruction` keyed by saved run-local prompt IDs. A single-result
algorithm writes one instruction entry; EmoPrompt writes all final-front entries.
These IDs are run-local IDs, not the source configuration's instruction IDs.
Older runs without this file require explicit numeric IDs. Evaluation continues
to use saved numeric prompt artifacts and the existing parquet filenames; no
prediction cache or idempotency feature has been added. Export to YAML is not
part of this command.

## `export-prompt`

Export selected saved prompts from a training run into one reusable prompt YAML:

```powershell
promptmoo export-prompt --cfg-path "expt\configs\algo_params_2.yaml" --ids best 0 1 --location "expt\configs\exported_prompts.yaml"
```

- `--cfg-path` is the algorithm-parameters YAML. Its `run.output_dir` locates the
  run relative to the working directory, matching `eval`.
- `--ids` accepts saved numeric run-local IDs and `best`. `best` expands to the
  final training selection, including all final Pareto-front members for EmoPrompt.
  Overlapping IDs are deduplicated in first-occurrence order.
- `--location` names one destination YAML file. Missing parent directories are
  created. An existing file is protected unless `--overwrite` is supplied.
- The YAML has one `prompt` block with shared prefix, skeleton, mappings, formats,
  evaluation directive, and input labels. `initial_instruction` contains all
  selected instruction maps, **renumbered from 0** in selection order. These new
  config IDs need not match the original run-local IDs.
- Selections with different shared rendering fields or task names are rejected;
  export those prompts into separate files. No datasets or LLMs are invoked.

Use the exported file as `algorithm.initial_prompt` in a training config, then
select its new instruction IDs with `algorithm.cfg_prompt_ids` or the CLI override.
