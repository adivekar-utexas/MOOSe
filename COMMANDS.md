# PromptMOO — Command Reference

All commands and their usage for the current YAML-path CLI. `train` and `eval`
take a main YAML file as a positional argument. The main file contains `name`,
`train`, `eval`, `dataset`, `prompt`, and `run`; the old `algorithm:` layout,
`--algo`, `--config-path`, and flat training/evaluation flags are not supported.

## Entry points

The package registers one console script:

```powershell
promptmoo <command> [options]
```

When running from source, the equivalent is:

```powershell
python -m prompt_moo <command> [options]
```

Examples below use `promptmoo`; substitute `python -m prompt_moo` if needed.
Windows PowerShell is assumed.

## Command overview

| Command | Purpose |
|---------|---------|
| `init dataset` | Generate a dataset and task-loss YAML template |
| `init prompt` | Generate an algorithm-independent prompt library |
| `init expt` | Generate a main experiment (algorithm/run/eval/infer) YAML template |
| `train` | Optimize prompts using a main YAML and its dataset/prompt references |
| `eval` | Evaluate saved prompts from a previous run |
| `infer` | Predict with one saved prompt without ground truths or metrics |

Generation is offline: no dataset downloads or LLM calls. Generated files are
protected unless `--overwrite` is supplied.

## Help

```powershell
promptmoo --help
promptmoo init --help
promptmoo init expt --help
promptmoo train --help
promptmoo train main.yaml --help
promptmoo eval main.yaml --help
promptmoo infer --help
```

Every registered command supports `-h` / `--help`, with descriptions, required
and optional arguments, examples, and applicable precedence rules. Help exits 0
without executing commands, creating model pools, downloading datasets, writing
files, or modifying configuration. Generic train/eval help needs no config;
`train CONFIG --help` and `eval CONFIG --help` read only the main YAML's algorithm
selector and dynamically expose that algorithm's native schema fields, even if
its dataset/prompt references do not exist. Displayed option defaults are schema
defaults, not resolved YAML values. The usage summaries below show common options,
not every algorithm-specific training field.

For example, `promptmoo train main.yaml --train.steps 6` replaces YAML
`train.steps`, running **6 optimization steps** with the default
`run.start_step = 1`. Explicit CLI fields take precedence over main YAML fields,
then schema defaults; nested overrides preserve sibling fields. Help never
applies overrides or validates execution-only requirements. Environment variables
are not configuration sources (model `api_key_name` is resolved only at runtime).

## Defaults and overrides

Examples below use PowerShell syntax. `train` and `eval` require a positional
main YAML path; there is no default configuration file. Their basic usage keeps
the YAML values (or schema defaults for omitted settings), while nested flags
override individual values without editing the YAML. Generation
commands require explicit destination paths and refuse to replace existing files
unless `--overwrite` is supplied.

---

## Evaluate GPO/OPRO carried-forward prompts

Use the experiment helper with an existing run directory and the main algorithm
YAML (the config path is explicit because run logs do not retain its source path):

```powershell
python expt\eval_carried_forward.py "D:\outputs\run" --config "D:\configs\main.yaml"
```

To regenerate only the step-to-prompt JSON mapping from an existing run, without
making evaluation-model calls:

```powershell
python expt\eval_carried_forward.py "D:\outputs\run" --map-only
```

`--dry-run` is retained as an alias for `--map-only`. Mapping-only mode does not
require `--config`; it includes only prompts that already have standalone
evaluation evidence at `<run>\evals\eval_prompt_id_<id>.parquet`.

The helper resolves the accepted prompt artifact at each step (or the old artifact
when rejected), writes `carried_forward_prompts.json` in the run directory, and
invokes the existing `promptmoo eval` implementation once with all unique IDs,
`size=250`, and `seed=42`. All selected prompts use the same test sample;
if fewer than 250 test records exist, all available records are used. Evaluation
metrics come from the main YAML; dataset/model reconstruction and evaluation
outputs follow the existing eval command. This makes real model calls.

Add `--map-only` to save/display only prompts with existing evaluation evidence
without evaluating. `--dry-run` is an alias. Repeated
IDs remain in the timeline but are evaluated only once. This helper expects
GPO/OPRO acceptance logs, not EmoPrompt population ledgers.

## `init dataset`

Generate a dataset and task-loss template.

```text
usage: promptmoo init dataset [-h] (--hf | --file) --path str [--overwrite]
```

| Option | Meaning / default |
|--------|-------------------|
| `--hf` | Generate a Hugging Face dataset template |
| `--file` | Generate a local CSV/Parquet dataset template |
| `--path str` | **Required.** Destination YAML file; no default |
| `--overwrite` | Replace an existing file; default: false |

Exactly one of `--hf` / `--file` is required; there is no default mode.
The output contains `dataset:` and nonempty `task_losses:` sections. Complete
source paths or Hugging Face identifiers, task metadata, output specifications,
and losses before training.

### Examples

```powershell
# Usage: local CSV/Parquet template, preserving any existing destination.
promptmoo init dataset --file --path expt\configs\dataset.yaml

# Variation: Hugging Face template, allowing replacement of the destination.
promptmoo init dataset --hf --path expt\configs\hf_dataset.yaml --overwrite
```

---

## `init prompt`

Generate an algorithm-independent initial-prompt template.

```text
usage: promptmoo init prompt [-h] --path str [--overwrite]
```

| Option | Meaning / default |
|--------|-------------------|
| `--path str` | **Required.** Destination YAML file; no default |
| `--overwrite` | Replace an existing file; default: false |

No algorithm selector is accepted. The output contains one `prompt:` section
with shared rendering fields and an `initial_instruction` library. Edit task
keys and input labels to match the dataset. Keep the other generated fields;
a different prefix or skeleton requires a separate prompt config. A task value
may be a string or `{instructions, criteria}`, where `criteria` maps the task's
frozen labels to descriptions (or `null`); see the README prompt section.

### Examples

```powershell
# Usage: create a new prompt template.
promptmoo init prompt --path expt\configs\prompts.yaml

# Variation: explicitly allow replacing an existing template.
promptmoo init prompt --path expt\configs\prompts.yaml --overwrite
```

---

## `init expt`

Generate a main experiment template (algorithm, run, eval and inference settings).

```text
usage: promptmoo init expt [-h]
           (--opro | --gpo | --textgrad | --tg | --text-g | --emoprompt | --emo-prompt)
           --path str [--overwrite]
           [--dataset-path str] [--initial-prompt-path str]
```

| Option | Meaning / default |
|--------|-------------------|
| `--opro` / `--gpo` / `--textgrad` / `--emoprompt` | **Exactly one required.** Algorithm selector; no default |
| `--tg` / `--text-g` | Aliases for `--textgrad` |
| `--emo-prompt` | Alias for `--emoprompt` |
| `--path str` | **Required.** Destination main YAML; no default |
| `--dataset-path str` | Dataset reference; default: `my_dataset.yaml` |
| `--initial-prompt-path str` | Prompt reference; default: `my_initial_prompts.yaml` |
| `--overwrite` | Replace an existing file; default: false |

Path options use hyphens, not underscores.
The output uses `name`, `train`, `eval`, `dataset`, `prompt`, and `run`, not
`algorithm:`. Complete model names and settings for each LLM role before running.
`api_key_name` is the **name of an environment variable** holding the key, never
the secret itself.

### Examples

```powershell
# Usage: OPRO template with the default dataset and prompt references.
promptmoo init expt --opro --path expt\configs\main.yaml

# Variation: GPO with custom references relative to the main YAML; allow replacement.
promptmoo init expt --gpo --path expt\configs\main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml --overwrite
```

---

## `train`

Optimize prompts using the main YAML and its referenced dataset/prompt files.

```text
usage: promptmoo train main.yaml [--train.steps int]
           [--train.cfg-prompt-ids list] [--train.task-llm.max-tokens int]
           [--dataset str] [--prompt str] [--run.output-dir str]
           [--run.start-step int] [--run.verbosity int] [--resume]
```

| Argument / option | Meaning / default |
|-------------------|-------------------|
| `main.yaml` | **Required.** Main YAML path; no default config file |
| `--train.steps int` | Override the configured optimization step count; default depends on algorithm |
| `--train.cfg-prompt-ids list` | Override seed-library selection; omitted selection follows algorithm defaults |
| `--train.task-llm.max-tokens int` | Override one model setting without replacing its siblings |
| `--dataset str` | Override the dataset YAML reference |
| `--prompt str` | Override the prompt YAML reference |
| `--run.output-dir str` | Override run location; schema default: `outputs/run` |
| `--run.start-step int` | Positive start step; schema default: `1` (fresh run) |
| `--run.verbosity int` | Nonnegative logging detail; schema default: `1` |
| `--resume` / `-resume` | Resume an interrupted run in `run.output_dir`; default: off |

Without `--resume`, training refuses a `run.output_dir` that already contains
`run_summary.json` and raises `DirectoryContainsPreviousResultException` before
building datasets or model pools. With `--resume`, an interrupted run restarts at
its first unfinished step (the recorded `error_step`) from the prompt and algorithm
state logged by the last completed step: the OPRO/GPO trajectory, the TextGrad
previous instructions and validation score, or the surviving EmoPrompt population
(restored from `pareto_fronts/` without re-scoring). `run.start_step` is ignored,
a completed run is skipped (exit 0), and a directory without `run_summary.json`
starts fresh. Resume is supported by OPRO, GPO, TextGrad and EmoPrompt.

A keyboard interrupt (Ctrl+C) may leave no `error_step`. Resume still reads
`steps_summary.jsonl` and retries the step after its last completed entry,
restoring that completed step's prompt/state. If no step completed, it restarts
at step 1. Prompts generated during an unfinished step are not used as checkpoints.

The OpenAI family runner (`expt/run_openai_family.sh`) runs only BRIGHTER and
HelpSteer2 with OPRO, GPO and TextGrad. Completed runs are skipped and unfinished
runs are resumed. WildGuard is excluded. There are no TextGrad delays or automatic
seed-changing retries; the shared dataset configurations are used unchanged.

EmoPrompt-only runners (BRIGHTER and HelpSteer2, no WildGuard):

- `bash expt/run_deepseek_family.sh` uses `emoprompt_params_deepseek.yaml`
  (DeepSeek task and optimizer, `AG0`) and writes under
  `./outputs/deepseek-decisions/emoprompt/<dataset>/`.
- `bash expt/run_decisions_family.sh` uses `emoprompt_params_decisions.yaml`
  (task: `openrouter/~typesafe/jev-latest` with `OPENROUTER_API_KEY`;
  optimizer: `openai/deepseek-v4.1-flash-max` with `AG0` at
  `http://localhost:20128/v1`) and writes under
  `./outputs/decisions/emoprompt/<dataset>/`.

Both use `p_mutate: 0.5`, `num_candidates: 3`, `population_size: 5`, six
optimization steps, and `--resume` to resume unfinished runs or skip completed
ones. Neither runner sleeps between runs. Set `PROMPTMOO_BIN` to override the
training executable.

Without overrides, configured YAML values and defaults for omitted fields are
retained. Training fields depend on the selected algorithm. Dataset/prompt
references, including CLI overrides, resolve relative to the main YAML; dataset
source paths resolve relative to the dataset YAML. Output paths resolve relative
to the working directory. On success, training prints the run output directory.

### Examples

```powershell
# Usage: train with the settings in the main YAML.
promptmoo train expt\configs\main.yaml

# Variation: override the configured step count and output directory for this run.
promptmoo train expt\configs\main.yaml --train.steps 5 --run.output-dir outputs\custom_run

# Variation: override one nested model setting, retaining its other settings.
promptmoo train expt\configs\main.yaml --train.task-llm.max-tokens 4096

# Variation: choose different dataset/prompt files relative to the main YAML.
promptmoo train expt\configs\main.yaml --dataset other_dataset.yaml --prompt other_prompts.yaml

# Variation: start at step 4 in the configured run directory with quieter logging.
promptmoo train expt\configs\main.yaml --run.start-step 4 --run.verbosity 0

# Variation: resume an interrupted run from its failed step.
promptmoo train expt\configs\main.yaml --run.output-dir outputs\custom_run --resume
```

---

## `eval`

Evaluate saved prompts from `run.output_dir` using a shared test sample.

```text
usage: promptmoo eval main.yaml [--eval.prompts list[str]]
           [--eval.metrics list[str]] [--eval.size float|null]
           [--eval.seed int] [--eval.task-llm.FIELD VALUE ...]
           [--run.output-dir str] [--run.verbosity int]
```

| Argument / option | Meaning / default |
|-------------------|-------------------|
| `main.yaml` | **Required.** Main YAML path; no default config file |
| `--eval.prompts list[str]` | Saved lowercase hash IDs, `best_macro` (OPRO/GPO/TextGrad) and/or `final_front` (EmoPrompt); default: the run's own final selection |
| `--eval.metrics list[str]` | Metrics in requested order; default: `["accuracy"]` |
| `--eval.size float\|null` | Positive fraction <= 1 or integral row count of the full test file, replacing the run's saved `test_size` (capped at the file's rows with a warning); default: `null` (the run's saved test split) |
| `--eval.seed int` | Nonnegative deterministic sampling seed; default: `42` |
| `--eval.task-llm.FIELD VALUE` | Evaluation task model; given fields override `train.task_llm` field by field. Default: `null` (reuse the run's saved task model). The task predictor is derived from this model |
| `--run.output-dir str` | Saved run location; schema default: `outputs/run` |
| `--run.verbosity int` | Nonnegative logging detail; schema default: `1` |

Defaults apply only when the YAML does not specify a value. The run directory
must contain a run summary with a reconstructable dataset and saved prompt
artifacts. If training used an output override, use that same directory here.
All selected IDs are evaluated sequentially on the **same** sampled test data.
The command prints a table with a row per prompt/task and metric value,
maximize/minimize direction, and saved evaluation artifact path. The table is
printed even with `--run.verbosity 0`. Per-sample predictions are stored in the
evaluation parquet under `raw_response`, alongside the rendered prompt, inputs,
ground truths and parsed predictions. For standard models, `raw_response` keeps
the exact completion in `raw_output` and adds per-task confidence and one-hot
probabilities; decision models retain the complete provider response.

### Examples

```powershell
# Usage: evaluate using the YAML settings and defaults for omitted values.
promptmoo eval expt\configs\main.yaml

# Variation: select prompts, use 25% of the test split, and change the sampling seed.
promptmoo eval expt\configs\main.yaml --eval.prompts '["a5defc","best_macro"]' --eval.size 0.25 --eval.seed 7

# Variation: evaluate a different saved run with an explicit metric list.
promptmoo eval expt\configs\main.yaml --run.output-dir outputs\other --eval.metrics '["accuracy","mae"]'

# Variation: evaluate with a different task model than training used.
promptmoo eval expt\configs\main.yaml --eval.task-llm.name openai/other-model --eval.task-llm.temperature 0
```

Replace `a5defc` with a saved prompt ID from the selected run. Choose metrics
appropriate for the task; a `size` greater than 1 is an integral row count.

### Pareto-group hypervolume sampling

| Option | Meaning / default |
|--------|-------------------|
| `--eval.pareto.pareto-sample-size int\|null` | Prompts per sampled group (a subset sampled for hypervolume), not the Pareto-front size; default `null` (disabled). Clamped to the Pareto-front size |
| `--eval.pareto.max-sampled-combinations int` | Maximum number of distinct sampled groups; default `10000` (all groups when fewer exist) |
| `--eval.pareto.metrics list[str]\|null` | Registered metrics (`accuracy`, `mae`, ...) forming one hypervolume objective per task; default `null` (falls back to `eval.metrics`) |
| `--eval.pareto.reference-point list[float]\|null` | Maximize-oriented reference, one value per task × metric (minimize metrics negated); default zeros |

Setting `eval.pareto.pareto_sample_size` ignores `eval.prompts` and evaluates
**every** saved prompt in `prompts/` on the shared test sample (eval size/seed
as above). Scores are cached in `evals/prompts-eval.jsonl`, keyed by prompt ID
and the evaluation-sample fingerprint (dataset, model, predictor, size, seed,
sampled rows); cached prompts are not re-evaluated. The exact Pareto front
(every prompt not dominated by another on the hypervolume objectives) is then
computed, and groups are sampled **only from that front** with `eval.seed`;
dominated prompts never appear in a group. Each group's hypervolume is written to
`evals/pareto/pareto_sample_size_<k>_samples_<n>.parquet` with columns `sample_id`
(1..n), `prompt_ids` (`{"prompts": [{"id", "eval-path"}, ...]}`), `hv`,
`objectives` and `reference_point`. A sibling `.json` records the best group and
the front (`pareto_front`: prompt IDs with objective vectors, `front_size`, `pool_size`).
The command prints the best group's `sample_id` (the Pareto-front ID), its
prompts with objective values, and its hypervolume.

```powershell
promptmoo eval expt\configs\main.yaml --eval.pareto.pareto-sample-size 5 --eval.pareto.max-sampled-combinations 10000
promptmoo eval expt\configs\main.yaml --eval.pareto.pareto-sample-size 3 --eval.pareto.metrics '["accuracy","mae"]' --eval.pareto.reference-point '[0,-1]'
```

---

## Reusing saved prompts

Every saved prompt is already a prompt-config YAML; there is no export step.
`prompts/prompt_<YYYYMMDDHHMMSS>_id_<id>.yaml` holds a `prompt:` block (rendering
fields plus a one-entry `initial_instruction` library keyed by the hash ID) and an
`artifact:` block (identity and lifecycle metadata, ignored for training).
`best_macro.yaml` holds the final selection of single-prompt algorithms in the
same shape. Point a main YAML's `prompt:` at either file and select entries with
`train.cfg_prompt_ids` when needed:

```powershell
promptmoo train expt\configs\retrain.yaml --prompt ..\..\outputs\run\best_macro.yaml
```

Older runs hold `prompts/prompt_<ts>_id_<id>.json`, `best_prompt.json` /
`best_prompt.yaml` or EmoPrompt's `Pareto-Front.json`; convert them once to
`.yaml` prompts, `best_macro.yaml` and `pareto-front.yaml` (IDs are unchanged, so
existing `evals/` results stay valid):

```powershell
python expt\migrate_prompts_to_yaml.py                  # every run below outputs\deepseek-decisions and outputs\decisions
python expt\migrate_prompts_to_yaml.py outputs\run
python expt\migrate_prompts_to_yaml.py --all outputs
```

`expt/run_pareto_eval.sh` runs this conversion itself for any run whose eval
fails on JSON prompt files, then retries that eval once.

---

## End-to-end workflow

### 1. Generate the three configuration templates

Generation is offline and refuses to overwrite existing files:

```powershell
promptmoo init dataset --file --path expt\configs\dataset.yaml
promptmoo init prompt --path expt\configs\prompts.yaml
promptmoo init expt --opro --path expt\configs\main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml
```

### 2. Complete the configuration

The main YAML uses **only** the new layout. Dataset and prompt values are paths,
resolved relative to the main YAML. Dataset source paths resolve relative to the
dataset YAML. Run output paths retain their working-directory semantics.

```yaml
name: opro
train:
  steps: 10
  batch_size: 32
  task_llm:
    name: openai/model
    api_key_name: PROMPTMOO_API_KEY
  optimizer_llm:
    name: openai/model
    api_key_name: PROMPTMOO_API_KEY
eval:
  metrics: [accuracy]
  size: null
  seed: 42
dataset: dataset.yaml
prompt: prompts.yaml
run:
  output_dir: outputs/run
  verbosity: 1
```

Fill model names and task metadata before training. The dataset document contains
`dataset` and nonempty `task_losses` mappings; the prompt document contains a
`prompt` mapping with the integer-keyed `initial_instruction` library. Every task
entry must be `{instructions: <text>, criteria: {<label>: <description or null>}}`;
plain-string instructions fail at parse time. Use `null` criteria to pass
instructions only.
Configuration inputs must use `.yaml` or `.yml`, including the main `prompt` reference; saved run prompts and `best_macro.yaml` qualify.

### 3. Train and evaluate

Set the environment variable named by `api_key_name` before running. Never put
an API key in the YAML or commit it to source control.

```powershell
# Use the completed YAML settings.
promptmoo train expt\configs\main.yaml
promptmoo eval expt\configs\main.yaml

# Alternatively, change training settings without editing the YAML.
promptmoo train expt\configs\main.yaml --train.steps 5 --run.output-dir outputs\custom_run

# Evaluation must point to the same overridden run directory.
promptmoo eval expt\configs\main.yaml --run.output-dir outputs\custom_run --eval.size 100
```

## Notes

### Overrides and list syntax

Morphic's inherited `Typed.parse_cli_args()` handles types, nested JSON and leaf patches.
CLI flags use hyphens only; Python attributes and YAML keys retain underscores. Nested settings and metrics remain typed classes. Precedence is
schema defaults < hydrated YAML < inline JSON/CLI leaf overrides; unrelated
siblings survive deep patches. Use JSON arrays, comma-separated values, or
repeated flags for lists (not space-separated positional list tokens).

`ConfigArgs(Typed)` contains `name: str`, `train: TrainArgs`, `dataset: str`,
`prompt: str`, `run: RunArgs`, and `eval: EvalArgs`. Training and evaluation
schemas describe nested settings, not commands. The selected algorithm's
existing descriptors supply its concrete `TrainArgs` fields.

All parsing calls the inherited `Typed.parse_cli_args()` without overrides.
Installed Morphic supports `TypedPath` for nested typed fields, but offers no
root YAML-file keyword and disables YAML settings sources by default. Root main,
dataset (`DatasetArgs`), and prompt documents therefore use the supported
`YamlConfigSettingsSource` through `settings_customise_sources`; no application
YAML decoding or intermediate configuration dictionary is needed for training.
A library `CliPositionalArg`/`CliUnknownArgs` schema separates the positional
main file from native flags. Native CLI values merge over the YAML source.

Resolved inputs remain typed through generator validation, dataset/model
construction, and algorithm builders. Legacy dictionary callers remain supported
separately; the CLI never converts its configuration to that legacy layout.
Dictionaries used for constructor keyword arguments and persisted prompt/run
artifacts are not intermediate configurations. No pools are built during parsing;
owned pools are stopped on training success or failure.

Evaluation reconstructs the saved run's dataset, samples the test split once,
and evaluates all selected IDs on that shared sample. `size` is a positive
fraction <= 1 or an integral count; null selects the full split. Metrics default
to `[accuracy]`. Saved six-character lowercase hash prompt IDs, `best_macro` and `final_front` resolve timestamped
prompt artifacts. Integer-ID legacy runs are explicitly unsupported.

The former `--algo <file>`, `--config-path`, top-level training/evaluation flags,
and `algorithm:` YAML layout are removed. Use `--help` for each command.


### Evaluate the final training selection

Each algorithm family has its own selector, resolved from the run's saved file
rather than a new ranking by test metrics:

| Selector | Algorithms | Saved file | Expands to |
|----------|------------|------------|------------|
| `best_macro` | OPRO, GPO, TextGrad | `best_macro.yaml` | The final prompt: OPRO/GPO's highest training-score trajectory entry (ties: latest; last accepted prompt when `num_candidates` is 1), TextGrad's last gate-accepted prompt |
| `final_front` | EmoPrompt | `pareto-front.yaml` | Every final Pareto-front member, evaluated as an ensemble |

Using a selector on a run of the other kind fails with a hint naming the right
one. Without any selection (and without Pareto sampling) eval uses the run's own
selector. Overlapping IDs are deduplicated in first-occurrence order. Without a
completed run's saved final selection, use explicit saved hash IDs.

```powershell
promptmoo eval expt\configs\main.yaml --eval.prompts '["best_macro","a5defc"]' --eval.size 0.25
```

Replace `a5defc` with an ID from the run. Integer-ID legacy selections are not
accepted; numeric keys in a newly authored seed library are a separate concept.

### Fixed selectors and saved prompt identity

Config generation supports only `opro`, `textgrad` (`tg`, `text-g`), `gpo`,
and `emoprompt` (`emo_prompt`), using a read-only lazy fixed mapping, not module
self-registration. Other implementations remain importable but are not selectors.

Saved prompt IDs are the first six **lowercase hexadecimal** SHA256 characters
of canonical JSON of the **complete** portable prompt content (sorted keys,
compact separators, UTF-8, including all task/rendering fields), excluding
artifact IDs and lifecycle timestamps. Identical content within a run reuses its
ID and file. If different content collides, append a newline and incrementing
integer salt (`1`, `2`, ...) to the canonical JSON before hashing until unused.
Files use `prompts/prompt_<YYYYMMDDHHMMSS>_id_<id>.yaml`, with **local time at
first save**, retained on reuse. The artifact stores `prompt_id` and `created_at`;
summaries, best/final selection and evaluation preserve that ID.
Integer-ID run artifacts and integer evaluation selections are rejected;
there is no legacy compatibility. Numeric seed-library keys in newly authored
prompt configs are not saved artifact IDs. Saved prompt files retain hash keys
and can be used directly as training input.

## `infer`

Run predictions independently of training and evaluation:

```powershell
promptmoo infer --path configs\algo\gpo_params.yaml --id abc123 --data inputs.parquet --infer.task-llm.name openai/model --infer.task-llm.temperature 0.2
```

`--id` is one saved six-character prompt ID in the configured `run.output_dir`.
Inference uses only one task LLM; omitted fields inherit `train.task_llm`, with
partial overrides in the algorithm YAML's `infer.task_llm` or dotted CLI flags.
No optimizer pools, ground-truth columns, losses, or metrics are required.
The dataset YAML still declares task metadata; input files need only its input
columns. The original `prompt` YAML is not read.

Input precedence is `--data`, then dataset `path.infer` (or `setup.path.infer`),
then `path.test`. `infer` paths default to null. Dataset paths resolve relative
to the dataset YAML; `--data` resolves from the working directory. CSV and
parquet are supported, selected by filename extension. For Hub datasets, use
`--data` or configure a local `dataset.path` inference/test file.

```yaml
infer:
  task_llm: null  # Inherit train.task_llm; partial mappings override individual fields.
  infer_size: null  # All rows; 0 < size <= 1 selects a fraction; > 1 is an integral count.
  seed: 42  # Deterministic sampling.
```

Oversized counts, empty inputs, null/missing inputs, invalid responses, and
output-column collisions fail loudly. Fractional counts round down with a
minimum of one row. Outputs preserve every original column and add
`pred_<task_name>` and `llm prompt` (the complete rendered per-row LLM prompt,
including model suffixes), plus `raw_response`. For standard models this is a
JSON record with `raw_output` (the exact model completion) and per-task
`answers`, including the parsed value, confidence and one-hot probabilities
over the task's discrete output classes. Continuous outputs have no finite
class distribution, so their confidence is null and probabilities are empty.
Decision-model responses remain the complete provider response JSON.
Predictions with saved label-to-code mappings are exported as the original
string labels, not internal numeric codes; unmapped predictions retain their
native values. Mapping codes must be unique for label export. No metrics are
produced and `eval` is unchanged.

Files are written to
`<run.output_dir>\infer\infer-<prompt_id>__<YYYYMMDDHHMMSS>.parquet`.
A same-stem JSON contains resolved safe model settings, seed, size, row count,
source paths, and input/prompt SHA-256 digests, never API-key values.
Existing output names are never overwritten.

Training `run_logs/step_NNNN.parquet` files include each task-model response in
the `predictions` record's `raw_response`; optimizer output is in
`meta_prompt_response`, and gradient/loss outputs are preserved in their
`gradients` and `feedbacks` records. For decision models, `raw_response` is the
complete serialized response object, including all fields returned by the
provider. Standard-model `raw_response` records preserve the exact completion
as `raw_output` and add decision-style `answers`; each discrete answer assigns
probability 1 to the generated class and 0 to the other classes, then computes
confidence with `(max(probabilities) - 1/n) / (1 - 1/n)`.
