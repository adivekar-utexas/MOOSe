# PromptMOO — Command Reference

All commands and their usage (v0.1.0). Usage examples below retain the
original CLI spellings; Morphic help uses typed metavariables (`str`, `int`,
`list[int]`, `list[str]`, and nullable types) instead of uppercase placeholders.
`train` additionally accepts `--initial-prompt` for `--algo.initial_prompt`;
`eval` additionally accepts `--prompt-ids` for `--ids` / `--id`. Space-separated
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
| `gen-dataset-config` | Generate a dataset + task-losses YAML template (`--hf` or `--file`) |
| `gen-prompt-config` | Generate an initial-prompt YAML template for a given algorithm |
| `gen-algo-config` | Generate an algorithm + run YAML template for a given algorithm |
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
                 {train,eval,gen-dataset-config,gen-prompt-config,gen-algo-config}
                 ...

Generate configs, train prompts, or evaluate saved prompts.

positional arguments:
  {train,eval,gen-dataset-config,gen-prompt-config,gen-algo-config}
    train               Optimize prompts using dataset and algorithm YAML files.
    eval                Evaluate saved prompts sequentially on the same sampled test data.
    gen-dataset-config  Generate dataset parameters and task losses using Morphic.
    gen-prompt-config   Generate an initial-prompt YAML template.
    gen-algo-config     Generate an algorithm and run YAML template.

options:
  -h, --help            show this help message and exit
```

---

## `gen-dataset-config`

```
usage: promptmoo gen-dataset-config [-h] [--hf | --no-hf] [--file | --no-file]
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
python -m prompt_moo gen-dataset-config --hf --path=expt/configs/my_dataset.yaml

# Local CSV/Parquet dataset template
python -m prompt_moo gen-dataset-config --file --path=expt/configs/my_local_dataset.yaml

# Regenerate an existing template
python -m prompt_moo gen-dataset-config --hf --path=expt/configs/my_dataset.yaml --overwrite
```

The output YAML contains a `dataset:` section (mode, input columns, setup,
task metadata, split sizes) and a `task_losses:` section. Edit `hf_id`,
`gt_col`, `output_spec`, `mappings`, and `loss` to match your data.

---

## `gen-prompt-config`

```
usage: promptmoo gen-prompt-config [-h]
                                   (--emo_prompt | --emoprompt | --gpo | --opro | --text-g | --textgrad)
                                   --path PATH [--overwrite]
```

| Option | Meaning |
|---|---|
| `--opro` | OPRO prompt template |
| `--gpo` | GPO prompt template |
| `--textgrad`, `--text-g` | TextGrad prompt template (aliases) |
| `--emoprompt`, `--emo_prompt` | EMO prompt template (aliases) |
| `--path PATH` | **Required.** Destination YAML file |
| `--overwrite` | Replace an existing file |

Exactly one algorithm selector must be true (validated by the typed schema).
Morphic help displays independent boolean flags, including `--no-*` forms,
rather than an argparse mutually exclusive group. Both generation commands
also accept `--no-overwrite`; TextGrad's `--text_g` is an additional spelling.

### Examples

```powershell
python -m prompt_moo gen-prompt-config --textgrad --path=expt/configs/my_initial_prompts.yaml
python -m prompt_moo gen-prompt-config --opro --path=expt/configs/my_initial_prompts.yaml
```

The output YAML contains the `prompt:` section (prefix, skeleton,
evaluation directive, mappings, output formats, input column labels, and
initial instructions). Edit the instruction keys and input labels to match
the chosen dataset.

---

## `gen-algo-config`

```
usage: promptmoo gen-algo-config [-h]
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
python -m prompt_moo gen-algo-config --textgrad --path=expt/configs/my_algo_params.yaml --dataset-path=my_dataset.yaml --initial-prompt-path=my_initial_prompts.yaml

# With explicit config folder layout
python -m prompt_moo gen-algo-config --opro `
    --path=expt/configs/my_algo_params.yaml `
    --dataset-path=expt/configs/my_dataset.yaml `
    --initial-prompt-path=expt/configs/my_initial_prompts.yaml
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
usage: promptmoo train [-h] --dataset DATASET --algo ALGO
                       [--algo.initial_prompt INITIAL_PROMPT]
                       [--output-dir OUTPUT_DIR] [--start-step START_STEP]
                       [--verbosity VERBOSITY]
```

| Option | Meaning |
|---|---|
| `--dataset DATASET` | **Required.** Dataset YAML (must have `dataset:` and `task_losses:` sections) |
| `--algo ALGO` | **Required.** Algorithm YAML (must have `algorithm.name`) |
| `--algo.initial_prompt INITIAL_PROMPT` | Prompt section YAML **or** saved prompt JSON artifact. Resolved relative to the current directory; if omitted, the algorithm YAML's `initial_prompt` reference is used (resolved relative to the algorithm file) |
| `--output-dir OUTPUT_DIR` | Overrides `run.output_dir` (default: `outputs/<run.name>`) |
| `--start-step START_STEP` | Positive integer; resume/crash recovery (`1` = fresh run) |
| `--verbosity VERBOSITY` | Nonnegative integer logging detail (config comments: 0..3, `>=3` suppresses litellm noise) |

The dataset's file paths resolve relative to the dataset YAML; an explicit
prompt path resolves relative to the working directory. On success the
command prints the run's output directory.

### Examples

```powershell
# Set the API key env var named by api_key_name in the algo YAML (e.g. AG0)
$env:AG0 = "your-api-key"

# Full run using the three separated config files
python -m prompt_moo train --dataset expt/configs/dataset.yaml --algo expt/configs/algo_params.yaml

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
python -m prompt_moo gen-dataset-config --hf --path=expt/configs/my_dataset.yaml
python -m prompt_moo gen-prompt-config --opro --path=expt/configs/my_initial_prompts.yaml
python -m prompt_moo gen-algo-config --opro `
    --path=expt/configs/my_algo_params.yaml `
    --dataset-path=expt/configs/my_dataset.yaml `
    --initial-prompt-path=expt/configs/my_initial_prompts.yaml

# 2. Edit the YAMLs: dataset id/columns/task, prompt instructions,
#    and per-role LLM settings (name, api_key_name, api_base, reasoning, ...)

# 3. Export the key(s) referenced by api_key_name, then train
$env:AG0 = "your-api-key"
python -m prompt_moo train --dataset expt/configs/my_dataset.yaml --algo expt/configs/my_algo_params.yaml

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
