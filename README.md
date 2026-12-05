# MOOSe

**Multi-objective prompt optimization for decision models and LLM judges**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11-3.13](https://img.shields.io/badge/python-3.11--3.13-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/prompt-moose.svg)](https://pypi.org/project/prompt-moose/)

<!-- Demo video: replace this block with the YouTube embed once the recording is ready. -->
> **Demo video:** coming soon.

## Citation

If you use MOOSe in your research, please cite:

```bibtex
@software{moose2026,
  title={MOOSe: Multi-Objective Prompt Optimization with Observable Gradients},
  author={Divekar, Abhishek and Darshan, Parth},
  year={2026},
  url={https://github.com/adivekar-utexas/MOOSe}
}
```

## Overview

Real applications rarely have a single objective. An LLM-as-a-judge prompt has
to score coherence, fluency, relevance and consistency at once, and a decision
model has to trade agreement against calibration. Most prompt optimization
algorithms are single-objective and published as standalone, incompatible
implementations.

MOOSe puts them behind one modular pipeline:

- **One 4-step loop**: predict, compute loss, compute gradient, optimize prompt.
- **Multi-task by construction**: per-task losses and gradients with a joint prompt update.
- **Four algorithms end to end**: OPRO, GPO, TextGrad and EmoPrompt, each runnable
  from YAML with its own config generator. PE2, EvoPrompt, COPLE and GEPA exist as
  importable classes but have no config generator or CLI selector.
- **Decision models and LLM judges**: a decision-task predictor for models that return structured choices.
- **Observability first**: predictions, feedbacks, gradients, meta-prompts and raw responses are logged per step.
- **Gradient conflict analysis**: cosine similarity across per-task textual gradients.
- **Offline config generation**: dataset, prompt and experiment YAML, written without a model call.

## Algorithm comparison

| Component | OPRO | GPO | TextGrad | EmoPrompt |
|---|---|---|---|---|
| Loss | Per-task numeric | Per-task numeric | Textual | Per-task numeric |
| Gradient | Score summary, no LLM | LLM-generated | LLM-generated | None, no gradient step |
| Optimizer | Top-k trajectory in the meta-prompt | Trajectory with an edit budget | Current instructions plus gradients | Population search with a Pareto front |
| Final selection | `best_macro` | `best_macro` | `best_macro` | `final_front` |

Every component is a `Typed` + `Registry` subclass, so changing algorithms is a
name in YAML rather than a code change.

## CLI at a glance

`train`, `eval` and `infer` all take the main YAML as a positional argument. The
file holds `name`, `train`, `eval`, `dataset`, `prompt` and `run`, plus an optional
`infer` block; the old `algorithm:` layout and flat train/eval flags are not
accepted. See [COMMANDS.md](src/prompt_moose/cli/COMMANDS.md) for the complete
reference.

```powershell
moose train expt\configs\main.yaml --train.steps 5
moose eval expt\configs\main.yaml --eval.prompts '["a5defc","best_macro"]' --eval.metrics '["accuracy","mae"]'
moose infer expt\configs\main.yaml --id a5defc --data inputs.parquet
```

## Training and explicit evaluation

All `.train()` implementations optimize and score candidates internally; held-out
evaluation is a separate saved-prompt operation.

```python
from prompt_moose import SingleRunContext

context = SingleRunContext.of("TextGrad", run_dir="path/to/run")
result = context.evaluate_prompt(prompt_id="a5defc", metrics=["accuracy", "mae"])
```

`evaluate_prompt` defaults to `split="test"` and writes
`evals/eval_prompt_id_<id>.parquet`. Other splits carry a suffix, so validation
selection never overwrites test evidence. Predictions that cannot be parsed stay in
the parquet but are excluded from metric pairs, and `valid_pairs` reports how many
rows each metric used. Metric errors are raised, not swallowed.

Fresh-process evaluation rebuilds standard datasets and models from the sanitized
`evaluation_settings` in `run_summary.json`, resolving credentials by
environment-variable name; it never downloads data. Custom pools without
configuration need a `model_config` override, and custom datasets without output
specs need a `dataset` override. Caller-owned pools are not stopped.

### Prompt artifacts

Each distinct prompt is saved as `prompts/prompt_<YYYYMMDDHHMMSS>_id_<id>.yaml`: a
`prompt:` block with rendering fields and a one-entry `initial_instruction`, plus an
`artifact:` block with identity metadata. Identical content reuses its ID, and
`config.initial_prompt_artifact` in the run summary points at the initial prompt.

- **OPRO, GPO, TextGrad** save `best_macro.yaml`, the final selection as a reusable
  prompt-config library.
- **EmoPrompt** saves `pareto-front.yaml` instead: the ordered final rank-0 members
  with full reloadable artifacts, training metrics, lineage and the aggregation
  policy. Training returns it as `pareto_front_artifact`; no single best prompt is
  chosen.

`--eval.prompts` accepts saved hash IDs plus the selectors `best_macro` and
`final_front`. `final_front` evaluates the whole saved EmoPrompt front as an
ensemble: majority vote for discrete outputs (ties follow front order), arithmetic
mean for continuous outputs. Per-member evidence goes to
`pareto_front_evals/eval_step_<step>_prompt_<index>.parquet` and ensemble evidence to
`eval_step_<step>.parquet`; the library result also returns `member_metrics`.
`EmoPromptSingleRunContext.evaluate_final_front(["mae"])` does the same for library
callers.

### Pareto evaluation

`eval.pareto.pareto_sample_size` scores every saved prompt on the validation split,
builds the exact non-dominated front, and samples groups from it. Only the
best-validation group is then evaluated on test, so the reported number is not a
maximum over test draws. Both values are recorded: `hv` for selection and `test_hv`
for reporting. Scores are cached in `evals/prompts-eval.jsonl`, keyed by prompt,
split, and a fingerprint of the sampled rows, so changing the data or the sample
invalidates them.

### Run artifacts

`run_logs/step_NNNN.parquet` holds one row per step: the batch, predictions,
feedbacks, gradients, optimizer prompts and responses, and the algorithm state.
`steps_summary.jsonl` is the crash-safe index, merged into `steps_summary` in
`run_summary.json`; there is no `steps_summary.json`.

Legacy `eval_step_N.parquet` files remain readable. Use
`SingleRunContext.load_eval_prompt_data(id, split="test")` for new evidence.
`moose train` and `moose eval` are separate operations, and the CLI selects the
algorithm-specific context from the run's saved algorithm name.

## Installation

Use Python 3.11–3.13. The current dependency pins do not provide a complete
wheel-based install on Python 3.14.

```bash
conda create -n prompt_moose python=3.12 --yes
conda activate prompt_moose

  # From PyPI:
  python -m pip install prompt-moose

# Or install from this checkout:
python -m pip install .

moose --version
```

`pyproject.toml` is the source of truth for runtime and optional dependencies.
For development and tests, use `python -m pip install -e '.[dev]'`, which also
includes plotting dependencies used by the test suite. If you only need plotting
and notebook analysis, use `python -m pip install '.[analysis]'`.

## Models and cost

Every LLM role is configured in YAML with a provider-prefixed model name, so any
model reachable through LiteLLM works. Nothing needs to be registered in the
package first.

### Model names

Two conventions exist and they are not interchangeable:

| Setup | `name` | `api_base` |
|---|---|---|
| Direct provider (OpenRouter, OpenAI, Anthropic, ...) | `openrouter/deepseek/deepseek-v4.1-flash` | `null` |
| Gateway or self-hosted OpenAI-compatible endpoint | `openai/deepseek-v4.1-flash-max` | the endpoint URL |

With a direct provider, the first segment selects the LiteLLM provider and the
rest is the provider's own model id. With a gateway, the `openai/` prefix sends
the remaining id to `api_base` unchanged. Mixing them fails: the gateway form
without an `api_base` raises `ModelNotMappedError`, and the direct form against
a gateway raises "is not a valid model ID".

`api_key_name` names the **environment variable** holding a key, never the key
itself. It may be one name or a list (`[KEY_1, KEY_2]`) to round-robin across
endpoints.

**Cost.** A full run (3 algorithms x 100 steps on SummEval, small task model and
a larger optimizer model) costs roughly **$5-10** through OpenRouter. A two-step
smoke run with `batch_size: 3` costs under **$0.10**.

## Set up an agent workspace

Run `moose agents init` in your project, or `moose agents init --path ./my-project`
from elsewhere (the project directory must exist). This writes `AGENTS.md` and a
skill with the bundled CLI reference. It does not launch an agent or require a
model key. Identical files are left alone; `--overwrite` refreshes only files
marked as generated by MOOSe. This is separate from the diagnostic `AGENTS.md`
that `moose train` writes within a run directory.

Decision-model runs use `call_decision_batch` from Slowburn 0.7.0 or newer.
The release workflow checks that the declared minimum supports this API.

### Publishing a release (maintainers)

1. Release and verify decision support in Slowburn, then set its minimum version
   in `pyproject.toml`. Smoke-check the installed MOOSe wheel with a decision model.
2. Add a repository secret named `PYPI_API_TOKEN` holding a PyPI API token scoped
   to the `prompt-moose` project. The first upload of a new project needs an
   account-scoped token, because a project-scoped token can only be created once
   the project exists; replace it afterwards.
3. Wait for `linting` and `tests` to pass on the reviewed commit. Push an annotated
   tag matching the package version, such as `v0.1.0`. Publish a GitHub release
   titled `[v0.1.0] Initial MOOSe release` on that tag to start the `release`
   workflow. It checks both archives and verifies the installed CLI at the
   declared Slowburn minimum before uploading.
4. Verify `python -m pip install prompt-moose` in a fresh environment outside the
   checkout, then run `moose --version` and `moose agents init`.

## Generate three reusable YAML files

Generation and training from separated files are implemented; automatically
opening the algorithm YAML is deferred. Dataset names do not select presets:
fill in explicit columns, tasks, output specifications, mappings, and losses.

```powershell
moose init dataset --hf --path=configs/dataset.yaml
# Use --file instead for a local CSV/Parquet dataset.
moose init prompt --path=configs/prompt.yaml
moose init expt --textgrad --path=configs/algorithm.yaml --dataset-path=dataset.yaml --initial-prompt-path=prompt.yaml
```

The console command is installed by installing the project (`pip install -e .`).
Without reinstalling, use `python -m prompt_moose` instead of `moose` in an
environment where the source package is importable. Existing output files are
protected; pass `--overwrite` only when replacing them intentionally.
The dataset command is implemented in `src/prompt_moose/cli/init_dataset.py`
using Morphic `Typed.parse_cli_args` (Morphic 0.2.4 or newer). It validates that
exactly one of `--hf` or `--file` is selected, creates parent directories, and
writes a template without downloading data or logging in. Dataset generation
uses the standalone `generate_dataset_config` helper, without selecting or
instantiating an algorithm.

- **Dataset YAML:** `dataset` plus `task_losses`. All preparation parameters are
  nested under `dataset.setup`. HF-only keys, including `require_login`, are
  absent in file mode. Edit the generic `target` task to match the real dataset.
- **Prompt YAML:** only `prompt`, with the rendering fields and the
  `initial_instruction` library. Match task keys and input labels to the dataset.
- **Experiment YAML:** `name`, `train`, `eval`, `dataset`, `prompt`, `run` and an
  optional `infer`. `dataset` and `prompt` hold paths relative to this file.

### Generate from a Jupyter notebook (.ipynb)

Run this cell in a kernel with MOOSe installed. No downloads or LLM calls
are performed. Paths are relative to the kernel working directory.

```python
from pathlib import Path
import prompt_moose.algorithm
from prompt_moose.config_generator import get_config_generator

folder = Path("configs")
generator = get_config_generator("textgrad")()
dataset_path = generator.generate_section(
    "dataset", mode="hf", filepath=folder / "dataset.yaml"
)
prompt_path = generator.generate_section(
    "prompt", filepath=folder / "prompt.yaml"
)
algorithm_path = generator.generate_section(
    "algo", filepath=folder / "algorithm.yaml",
    dataset_path="dataset.yaml", initial_prompt_path="prompt.yaml"
)
print(dataset_path, prompt_path, algorithm_path, sep="\n")
```

Use `mode="file"` for local datasets; use another registered algorithm selector
for its prompt/algorithm schema. Edit generated placeholders before execution.
Train with the edited files, then evaluate saved prompt IDs (0 is the initial prompt; choose optimized IDs from the run summary):

```powershell
python -m pip install -e .
$env:MOOSE_API_KEY = "your-api-key"
moose train "configs\algorithm.yaml" --run.output-dir "outputs\my_run"
# Optional: select a different instruction ID from the same prompt file.
# moose train "configs\algorithm.yaml" --train.cfg-prompt-ids 1 --run.output-dir "outputs\alternate"
# Ensure run.output_dir in the algorithm YAML matches the training output directory.
moose eval "configs\algorithm.yaml" --eval.prompts a5defc bd5ace --eval.size 0.25 --eval.seed 42 --eval.metrics "[accuracy,mae]"
```

Before running, edit the generated YAML: set dataset file paths or HF source,
input columns, numeric task/output specs, matching prompt instruction keys, and
provider-prefixed model names for every required LLM role. If a model uses a
custom `api_key_name`, set that environment variable instead. Keep credentials
out of YAML; running these examples makes API calls and can incur costs. Use a
fresh output directory when repeating training. The initial prompt may also be
a saved prompt JSON artifact. Replace `moose` with `python -m prompt_moose`
if the console command is not on PATH.

### Equivalent Python: train, then evaluate prompt 0

Use the same edited YAML files as the CLI example. Set the credential environment
variable in the shell before invoking `python your_script.py` (or in the notebook
kernel's environment). No CLI parsing is needed:

```python
from prompt_moose import SingleRunContext
from prompt_moose.cli.train_eval import load_training_config

# Select a different output directory from the CLI example.
generator, config, root = load_training_config(
    dataset_path=r"configs\dataset.yaml",
    algorithm_path=r"configs\algorithm.yaml",
    initial_prompt_path=r"configs\prompt.yaml",
    output_dir=r"outputs\my_python_run",
)
algorithm, training = generator.instantiate(config, base_dir=str(root))
try:
    run = algorithm.train(
        dataset=training.dataset,
        initial_prompt=training.initial_prompt,
        output_dir=config.config.run.output_dir,
        start_step=config.config.run.start_step,
    )
finally:
    # These pools belong to this script, not to the evaluation context.
    pools = {id(pool): pool for pool in training.llms.values()}
    for pool in pools.values():
        pool.stop()

context = SingleRunContext.of(config.config.name, run_dir=run["output_dir"])
result = context.evaluate_prompt(prompt_id="a5defc", metrics=["accuracy", "mae"])
print(result["metrics"])
print(result["path"])
```

Evaluation reconstructs its own task-model pool and stops it after prediction.
For an existing run, only the final three lines starting with context creation
are needed. To reuse a caller-owned pool, pass `task_llm=pool`; evaluation will
not stop it. Both entry points print accuracy/MAE values and directions and
persist the same evaluation evidence format.

Training does not evaluate held-out data. CLI evaluation is test-only (`--split`
is not supported). `--eval.prompts` accepts six-character lowercase hash prompt IDs, `best_macro` (OPRO/GPO/TextGrad) or `final_front` (EmoPrompt).
IDs are evaluated sequentially on the same deterministic test sample.
`--eval.size` accepts a positive fraction <= 1 (floor of fraction × test size,
minimum one sample) or an integral sample count > 1. When set (on the CLI or in
the main YAML `eval:` block) it replaces the run's saved `test_size`: the size
applies to the full test file, and a count above its rows is capped with a warning.
Omit it to use the run's saved test split (its `test_size`). Sampling defaults to `--eval.seed 42`; logging
defaults to `--run.verbosity 1`. Each ID saves `evals/eval_prompt_id_<id>.parquet`
within that run. Algorithm configuration contains training settings only; evaluation is
configured separately through the saved-prompt evaluation command. Generator APIs accept `GeneratedConfig` or `RuntimeArgs`,
not raw mappings. Construct a model from serialized input with
`generator.from_values(raw_values)`; override and validation methods return a
new model rather than mutating the input. YAML serialization happens only at
the file boundary. Accuracy
maximizes exact-label matches; MAE minimizes numeric absolute error. Use both
only for numeric labels (for example, ordinal integer ratings), not arbitrary
string categories. The summary config.initial_prompt_artifact identifies the initial prompt; use an ID from
`final_prompt_ids` in the run summary to evaluate an optimized prompt.

## Experiment YAML

`moose init expt` writes one main YAML with seven top-level keys:

```yaml
name: opro              # algorithm: opro | gpo | textgrad | emoprompt
train:                  # algorithm settings and per-role LLM blocks
  steps: 8
  batch_size: 32
  cfg_prompt_ids: null
  task_llm: {name: ..., api_key_name: ...}
  optimizer_llm: {name: ..., api_key_name: ...}
eval:                   # metrics, prompt selection, sampling
  metrics: [accuracy]
  prompts: null
  size: null
  seed: 42
  pareto: {pareto_sample_size: null}
dataset: dataset.yaml   # path, relative to this file
prompt: prompts.yaml    # path, relative to this file
run:                    # output location and logging
  name: my_run
  output_dir: outputs/my_run
  start_step: 1
  verbosity: 1
infer:                  # optional; inherits train.task_llm
  task_llm: null
  infer_size: null
  seed: 42
```

The CLI accepts only this layout; the older `algorithm:` document is rejected.
`default_config()` is a Python helper that still returns a legacy mapping for
`AlgorithmBuilder` and is not a CLI input format.

- **`name`** selects the algorithm. Only `opro`, `gpo`, `textgrad` (aliases `tg`,
  `text-g`) and `emoprompt` (alias `emo_prompt`) have config generators.
- **`train`** holds that algorithm's settings. The generated template lists exactly
  which fields apply, each with a comment. `cfg_prompt_ids` chooses entries from
  the prompt file's instruction library; `--train.cfg-prompt-ids` overrides it.
- **LLM blocks** require a model `name` and an `api_key_name`, which is the name of
  an environment variable (or a list of names to round-robin across endpoints),
  never the key itself. `api_base: null` uses LiteLLM provider routing; set it only
  for a gateway or self-hosted OpenAI-compatible endpoint. `reasoning` accepts
  `none`, `low`, `medium`, `high`, `xhigh` or `max`.
- **`dataset`** and **`prompt`** are file paths resolved relative to this YAML. Their
  own contents are described below.
- **`eval`** configures saved-prompt evaluation only; training never reads the test
  split.
- **`run`** controls the output directory, resume point and logging verbosity.

Overrides follow one precedence rule: explicit dotted CLI values, then the main
YAML, then schema defaults. Nested overrides replace only the named field and keep
its siblings. `run.output_dir` and `--data` resolve from the working directory;
dataset and prompt references resolve from the main YAML.

### Dataset YAML

`dataset.mode` is `file` or `huggingface`. A file source maps logical splits to
CSV/parquet paths under `dataset.setup.path`; a Hugging Face source uses `hf_id`,
optional `hf_config` and `hf_split_configs`, and `split_map` expressions. HF
`setup()` downloads, selects required columns, normalizes labels, drops invalid
rows and saves prepared splits under `data_dir`; later reads reuse them.
`setup(force_download=True)` refreshes them, and `setup(base_dir=...)` prepares an
alternate directory without mutating the frozen instance. `hf_api_key` names the
environment variable holding a token (never the token itself), and
`require_login: true` requires it rather than prompting.

`dataset.tasks` maps task name to `task_name`, `task_description`, `gt_col`,
`output_spec` (`ordinal_int`, `ordinal_str`, `categorical`, `float_range`, ...),
and optional `mappings` and `loss`. `task_name` is filled from the key when
omitted. When no validation source is given, `val_fraction` (default 0.2) or
`val_size` is held out of training before `train_size` is applied.

### Prompt YAML

`prompt.initial_instruction` maps seed integer keys or saved hash IDs to
`{task_name: instruction}`. Each instruction is the structured mapping
`{instructions, criteria}`; `criteria` maps each frozen label to a description or
`null`. Plain-string instructions and the old `initial_instructions` list are
rejected. Labels come from the task's mapping, its ordinal levels, or its
categorical labels; float-range tasks have none. Missing labels fall back to
`output_spec.criteria`, then `null`, and the frozen order is preserved.

Prompt artifacts are `artifact_version: 2`; version-1 or unversioned artifacts
with string instructions are rejected. `PromptTemplate.save_artifact(directory)`
and `load_artifact(path)` read and write portable prompt YAML outside a training
job. Saved prompt IDs are six lowercase hex characters of the canonical prompt
content; identical content reuses its ID.

Root files are parsed with pydantic-settings' native `YamlConfigSettingsSource`
through Morphic's inherited `Typed.parse_cli_args`, so CLI values, nested JSON and
dotted leaf overrides all stay typed.

## Architecture

![MOOSe architecture: dataset and prompt YAML feed the 4-step loop, with per-step artifacts logged for analysis.](figures/architecture.svg)

### Core Components

The framework uses a clean 4-step optimization loop:

1. **Task Predictor**: Generates predictions using task LLM
2. **Loss Computer**: Calculates feedback (numeric/textual) from predictions
3. **Gradient Computer**: Generates improvement suggestions from feedback
4. **Prompt Optimizer**: Updates prompt based on gradients

### Data Structures

All data structures are immutable (using Morphic's `Typed`):

- `Task`: Task definition with name, description, and instruction
- `DatasetSample`: Single sample with inputs and ground truths
- `Batch`: Collection of samples for one step
- `PredictionResult`: LLM prediction for a sample
- `NumericFeedback`: Numeric loss/score
- `TextualFeedback`: Textual description of errors
- `TextGradient`: Improvement suggestion

### LLM Worker Pools

Each LLM has its own worker pool with configurable:
- Number of workers (concurrency)
- Rate limits (calls/min, input tokens/min, output tokens/min)
- Prompts for different roles
- Model and temperature settings


## Project structure

```
.
├── src/prompt_moose/
│   ├── algorithm/            # OPRO, GPO, TextGrad, EmoPrompt (CLI-selectable)
│   ├── cli/                  # train, eval, infer, init dataset/prompt/expt, agents init
│   ├── prompt_algorithm.py   # the 4-step training loop
│   ├── task_predictor.py     # step 1: predictions
│   ├── loss_computer.py      # step 2: per-task feedback
│   ├── gradient_computer.py  # step 3: per-task textual gradients
│   ├── prompt_optimizer.py   # step 4: prompt update
│   ├── observability.py      # per-step Parquet artifacts
│   ├── data_structures.py    # Typed data objects
│   └── config_generator.py   # offline dataset/prompt/experiment YAML
├── configs/                  # example dataset, prompt and experiment YAML
├── expt/                     # datasets, analysis notebooks, family runners
├── tests/                    # unit and integration tests
├── figures/                  # README assets
├── .github/workflows/        # gated release workflow
└── pyproject.toml            # packaging and dependencies
```

## Design Principles

1. **Immutable Data Objects**: All data structures use Morphic's `Typed` pattern for immutability and validation
2. **Registry Pattern**: All transformers (predictors, computers, optimizers) use Morphic's `Registry` for extensibility
3. **Worker Pools at LLM Level**: Each LLM pool has its own rate limits and worker count
4. **Dict Keys for Multitask**: Using `str` for single task, `Tuple[str, ...]` for combined tasks
5. **Kwargs for Algorithm Context**: Components receive `**kwargs` with algorithm-specific state
6. **Observability First**: Every operation logged to structured JSON for analysis
7. **Zero Backward Compatibility**: Clean slate design without legacy compromises

## Contributing

1. Follow the established patterns (Typed for data, Registry for transformers)
2. Add comprehensive tests for new components
3. Update documentation when adding features
4. Use proper type hints throughout
5. Run `pytest --tb=short -rf tests/` and fix any regression you introduce

## License

See LICENSE file.

### Reuse trained prompts

Saved prompts are already prompt-config YAMLs, so no export step is needed: point a
main YAML's `prompt:` at `outputs\<run>\best_macro.yaml` or any
`outputs\<run>\prompts\prompt_<ts>_id_<id>.yaml`, selecting entries with
`train.cfg_prompt_ids` if needed. Convert runs saved with JSON prompt files once with
`python expt\migrate_prompts_to_yaml.py --all outputs`. See
[COMMANDS.md](src/prompt_moose/cli/COMMANDS.md#reusing-saved-prompts).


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
