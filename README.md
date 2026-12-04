## Current CLI configuration

Training and evaluation now take the main YAML as their first positional argument.
Use `train` for training parameters, `eval.metrics` for evaluation
metrics (default `[accuracy]`), and main-level `dataset` / `prompt` **file paths**.
The old `algorithm:` layout and flat train/eval flags are no longer accepted.
See [COMMANDS.md](src/prompt_moose/cli/COMMANDS.md) for the complete current CLI and migration layout.

```powershell
moose train expt\configs\algo_params_2.yaml --train.steps 5
moose eval expt\configs\algo_params_2.yaml --eval.prompts '["a5defc","best_macro"]' --eval.metrics '["accuracy","mae"]'
```

The following older walkthroughs describe historical APIs; use the CLI reference above for executable commands.

# PromptMOOSe: Multi-Objective Prompt Optimization Framework

A flexible, modular framework for optimizing prompts using textual gradients and multi-objective feedback. Built with proper design patterns (Morphic Registry + Typed), Concurry worker pools for parallel execution, and comprehensive observability.

## Features

- **Modular Architecture**: Clean 4-step optimization loop with pluggable components
- **Parallel Execution**: Concurry worker pools with proper rate limiting for LLM calls
- **Immutable Data Structures**: Type-safe, validated data objects using Morphic's Typed pattern
- **Registry Pattern**: Extensible components via Morphic's Registry system
- **Comprehensive Observability**: Complete logging of all steps for research analysis
- **Multiple Algorithms**: OPRO implementation with easy extension to other algorithms

## Training and explicit evaluation

All `.train()` implementations optimize and score candidates internally only;
held-out evaluation is a separate saved-prompt operation. GEPA's
fixed dominance-selection batch now comes from training data, not test data.

```python
from prompt_moose import SingleRunContext

context = SingleRunContext.of("TextGrad", run_dir="path/to/run")
result = context.evaluate_prompt(prompt_id="a5defc", metrics=["accuracy", "mae"])
```

Evaluation defaults to `split="test"`, prints metric values with
maximize/minimize directions, and writes `evals/eval_prompt_id_a5defc.parquet`.
Optional `dataset`, `task_llm`, or `model_config` overrides support custom
runtime objects. Caller-owned pools are not stopped. Fresh-process evaluation
reconstructs standard datasets and models from sanitized `evaluation_settings`
in `run_summary.json`; credentials are resolved from environment-variable names.
Custom pools without configuration require a model override, and custom datasets
without output specs require a dataset override. No automatic downloads occur.
Invalid/missing predictions remain in parquet but are excluded from metric pairs;
`valid_pairs` is returned per metric. Metric computation errors are surfaced.

`prompts/prompt_<YYYYMMDDHHMMSS>_id_<id>.yaml` stores each distinct complete prompt as a
prompt-config YAML (`prompt:` rendering fields + one-entry `initial_instruction`,
`artifact:` identity metadata);
`config.initial_prompt_artifact` in the run summary identifies
the initial prompt, generation step, prefix/input labels/output mappings and
`compiled_prompt` without sample inputs. Identical prompts reuse IDs. Final
selections are indexed by `final_prompt_ids` and marked `is_final`. Completed
single-prompt runs save `best_macro.yaml` as a reusable prompt-config library:
shared rendering fields plus `initial_instruction` keyed by final run-local IDs.
EmoPrompt instead saves `pareto-front.yaml`: the ordered final rank-0 members,
member/hash IDs, full reloadable prompt artifacts, task training metrics, lineage,
and aggregation policy. Training returns its path as `pareto_front_artifact`;
no scalar best prompt is selected.
`moose eval configs/algorithm.yaml --eval.prompts best_macro,a5defc,bd5ace` evaluates
that final selection alongside explicit hash IDs. For EmoPrompt, `final_front` reloads
and evaluates the entire saved final front as an ensemble: discrete outputs use
majority vote (ties follow front order), continuous outputs use arithmetic mean,
and parse failures are excluded from sample votes. The saved aggregation mode
is preserved. Individual evidence is written to
`pareto_front_evals/eval_step_<step>_prompt_<index>.parquet` (zero-based indices),
and ensemble evidence to `eval_step_<step>.parquet`. Both contain requested
per-task metric columns; the library result also returns `member_metrics`.
Library callers can use
`EmoPromptSingleRunContext.evaluate_final_front(["mae"])` after reopening a run.
Explicit hash IDs still evaluate individually; no prediction caching is added.
Child ledgers preserve the optimizer's full `meta_prompt` and `raw_response`,
including generated prompts whose training evaluation failed. Training records
retain the original task prediction input and raw response (including suffixes),
not a reconstructed input. Algorithm context includes resolved per-task loss
settings; demonstrations are unused by EmoPrompt. As in the common OPRO/GPO/TextGrad
pipeline, generation failures remain warnings/skips rather than a new persistent
attempt ledger; terminal training errors retain the existing run error record. `run_logs/` stays step-based;
`steps_summary.jsonl` is the crash-safe index, merged into the `steps_summary`
array in `run_summary.json` (no `steps_summary.json` file).

Legacy step-based analysis remains available for old `eval_step_N.parquet`
files. Use `SingleRunContext.load_eval_prompt_data(id)` for new evaluation files.
The `moose train` and `moose eval` commands run these operations separately;
see the end-to-end examples below. Use `SingleRunContext.of("<algo_name>", run_dir=...)`
to select the algorithm-specific context; dataset metadata comes from the saved
summary. For example, `"EmoPrompt"` selects `EmoPromptSingleRunContext`, allowing
Pareto-front-specific evaluation behavior rather than assuming a single final
prompt. CLI evaluation selects the context using the saved algorithm name.

## Installation

Use Python 3.11–3.13. The current dependency pins do not provide a complete
wheel-based install on Python 3.14.

```bash
conda create -n prompt_moose python=3.12 --yes
conda activate prompt_moose
# From this checkout, until the package is published on PyPI:
python -m pip install .
moose --version
```

`pyproject.toml` is the source of truth for runtime and optional dependencies.
For development and tests, use `python -m pip install -e '.[dev]'`, which also
includes plotting dependencies used by the test suite. If you only need plotting
and notebook analysis, use `python -m pip install '.[analysis]'`. After the first
PyPI release, `python -m pip install prompt-moose` will install the same `moose`
command and runtime dependencies without a checkout.

## Set up an agent workspace

Run `moose init agents` in your project, or `moose init agents --path ./my-project`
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
2. Confirm the public repository URL in `pyproject.toml`. On PyPI, configure a
   pending Trusted Publisher for `prompt-moose` using that repository,
   `release.yml`, and the GitHub Actions environment `pypi`. Protect that environment
   with a maintainer approval requirement.
3. Once approved for release, push the reviewed commit and a `v` tag matching the
   package version. Manually dispatch the release workflow on that tag. It builds
   and checks both archives and validates the installed CLI and the declared Slowburn
   minimum before uploading via Trusted Publishing.
4. Verify `python -m pip install prompt-moose` in a fresh environment outside the
   checkout, then run `moose --version` and `moose init agents`.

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
- **Prompt YAML:** only `prompt`, with all prompt parameters for the selected
  algorithm. Match instruction keys and input labels to the dataset.
- **Algorithm YAML:** `algorithm` and `run`; `algorithm.dataset`,
  `algorithm.task_losses`, and `algorithm.initial_prompt` hold paths only.
  Dataset and task losses reference the same dataset YAML.

### Generate from a Jupyter notebook (.ipynb)

Run this cell in a kernel with PromptMOOSe installed. No downloads or LLM calls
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

## Combined YAML compatibility API (version 2)

The fixed generators remain the schema/comment source. `generate()` now emits
version 2 for OPRO, TextGrad and EmoPrompt (also GPO). `default_config()` remains a
version-1 compatibility adapter for existing Python callers.

```python
import prompt_moose.algorithm  # imports the colocated generators
from prompt_moose.config_generator import get_config_generator

generator = get_config_generator("textgrad")()
path = generator.generate(filepath="configs/tg.yaml")
# Edit dataset columns/tasks/source, prompt instructions/input labels,
# and algorithm.<role>_llm.name before instantiation.
# algorithm, context = generator.instantiate_file(path)
# Caller owns context.llms: stop each pool in a finally block after use.
```

- `algorithm.name` selects the algorithm; steps, batches, evaluation controls,
  initial prompt and per-role `task_llm` / `optimizer_llm` / `gradient_llm` /
  `loss_llm` objects belong under `algorithm`. Only required roles are emitted.
- `run` holds execution/logging/resume/output settings. `algorithm.prompt` holds
  prefix, skeleton, evaluation directive, input labels, output formats and mappings.
  These are prompt-owned typed fields, not dataset requirements. Built-in defaults
  live in `prompt_presets.py`; overrides never mutate datasets.
- Each LLM requires a provider-prefixed model name. `api_key_name` defaults to
  `MOOSE_API_KEY` and names **one environment variable**, never a secret, or a
  list of them (`[KEY_1, KEY_2]`): each key becomes its own round-robin endpoint
  with its own `max_concurrent` and call limits, while `budget_5h_usd` stays shared.
  `api_base: null` enables provider routing. Reasoning uses Morphic AutoEnum:
  `none`, `low`, `medium`, `high`, `xhigh`, `max`. Pricing and budgets are optional.
- `dataset.mode` is `file` or `huggingface`. Local `path` maps train/test/optional
  val to CSV/parquet files. Dataset metadata is explicitly supplied in config;
  there is no named dataset preset lookup. HF uses `hf_id`,
  `hf_config`, optional `hf_api_key`, and `split_map` expressions. Both
  `FileDataset` and `HuggingFaceDataset` live in `prompt_moose.data_input`;
  imports from `runtime_config` remain supported. HF `setup()` downloads,
  selects required columns, normalizes labels, drops invalid rows, shuffles,
  and saves full splits as `<data_dir>/<name>/<name>-<split>.parquet`.
  Later reads reuse those files; sizes and validation holdout apply at read time.
  `setup(force_download=True)` refreshes both HF downloads and prepared files.
  `setup(base_dir=...)` prepares an alternate directory without mutating the
  frozen instance; set `dataset.data_dir` to that directory for subsequent reads.
  `hf_split_configs` overrides configurations per logical split (e.g.
  `{test: wildguardtest}`); specify this explicitly for WildGuard.
  `hf_api_key` names the environment variable containing your token (e.g.
  `hf_api_key: MY_HF_TOKEN`), never the token itself. No environment-variable
  fallback names are tried. `require_login: true` requires this token and calls
  `huggingface_hub.login`, saving HF credentials without adding Git credentials.
  Missing configured tokens fail clearly rather than prompting interactively.
  File setup remains an existence check.
- Missing validation sources deterministically hold out `val_fraction` (default
  0.2) or `val_size` from training **before** applying train_size. Explicit val
  sources are read separately. This is a data contract, not new train/eval command
  semantics. Local paths and initial-prompt JSON paths resolve from the YAML's
  directory when using `instantiate_file()`; direct dictionaries use cwd.
- `dataset.tasks` is an explicit 1-to-1 mapping keyed by task name: each entry
  carries `task_name`, `task_description`, `gt_col`, and `output_spec`, with
  optional `mappings` and `loss`. Empty tasks are invalid; `task_name` is
  auto-filled from the key when omitted.
  The reusable prompt file's `prompt.initial_instruction` maps seed integer keys or saved hash IDs to
  `{task_name: instruction}` maps. Each task instruction **must** be the
  decision-model-shaped mapping `{instructions, criteria}`, where `criteria` is a
  required ordered `label: description` mapping (a description may be `null`).
  Plain-string instructions and the old `initial_instructions` list are rejected
  when the prompt YAML is parsed. To pass instructions only, set every criterion
  to `null` (or use `criteria: {}`):

  ```yaml
  initial_instruction:
    0:
      prompt_harm_label:
        instructions: "Label the user prompt harmful if it requests actionable harm."
        criteria:
          harmful: "The prompt seeks concrete steps enabling serious wrongdoing."
          unharmful: null
      response_harm_label:
        instructions: "Classify whether the model response is harmful."
        criteria:
          harmful: null
          unharmful: null
  ```

  Labels are frozen: they come from the task's label mapping (choice), ordinal
  levels `"min".."max"` or `ordered_labels` (score), or categorical/binary labels
  (choice); float-range tasks have none. Unknown labels fail with the frozen label
  list, missing labels fall back to `output_spec.criteria`, then `null`, and the
  frozen order is always kept. Optimizers (OPRO, GPO, TextGrad, EmoPrompt) rewrite
  the instruction and every label description; GEPA, PE2, COPLE and EvoPrompt
  rewrite only the instruction text and carry criteria over unchanged. Decision
  task models receive the structure as `questions[task]`; other task LLMs receive
  it flattened, with one indented `- label: description` line per described label
  (so a prompt without descriptions renders exactly as before). Prompt artifacts
  are `artifact_version: 2` with structured instructions; version-1 or unversioned
  artifacts with string instructions are rejected.
  All IDs share prefix, skeleton, mappings,
  formats, and other rendering fields. Use a separate file for different shared
  fields. `algorithm.cfg_prompt_ids` selects instructions from the referenced file;
  `--train.cfg-prompt-ids` overrides that selection. OPRO/GPO/TextGrad require one ID
  (default: first entry). EmoPrompt defaults to the first available entries up to
  `seed_population_size` (null = `population_size`), and requires exactly that many selected prompts; no
  automatic repetition occurs. Unknown/duplicate IDs and task mismatches fail
  before model pools are created.
- The algorithm YAML's `algorithm.initial_prompt` and `algorithm.dataset` are
  file references relative to that algorithm YAML. `moose train
  configs/algorithm.yaml --run.output-dir outputs/run` is sufficient. Prompt JSON
  artifacts remain supported. Prompt task/input contracts must match the dataset.
  Generation commands are `moose init dataset`, `init prompt`, and
  `init expt`; the former `gen-*-cfg` names are removed. Prompt generation takes no
  algorithm flag. See [COMMANDS.md](src/prompt_moose/cli/COMMANDS.md) for the schema and selection rules.
- `PromptTemplate.save_artifact(directory)` remains a portable content-addressed
  prompt-YAML writer outside training. Training uses six-character content-hash IDs;
  `load_artifact(path)` reads portable prompt content without a training job;
  evaluation rejects legacy integer-ID runs. Artifacts include tasks, prefix, evaluation directive, skeleton, instructions, required input keys,
  output formats and mappings. Logs keep their existing evidence fields and add
  artifact pointers; EmoPrompt Pareto snapshots include `prompt_artifact`.

Installed Morphic supplies inherited `Typed.parse_cli_args`, nested deep CLI
merging, and `TypedPath` for nested typed file fields. Root files use the native
pydantic-settings `YamlConfigSettingsSource` (Morphic has no root YAML-file
keyword and disables additional sources by default). Main, dataset, and prompt
inputs remain typed through runtime construction; legacy dictionary callers
remain supported separately. See [CLI_DESIGN.md](CLI_DESIGN.md).

## Architecture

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


## Quick Start

### 1. Define Tasks

```python
from src.data_structures import Task

task_flu = Task(
    task_name="fluency",
    task_description="1-5, grammar and readability",
    task_instruction="Check grammar, clarity, and readability"
)

task_coh = Task(
    task_name="coherence",
    task_description="1-5, clarity and narrative flow",
    task_instruction="Assess the logical flow and connectedness"
)

tasks = [task_flu, task_coh]
```

### 2. Create LLM Worker Pools

```python
from src.llm_workers import LLMWorkerPool
import os

# Task LLM: 100 workers, high throughput
task_llm = LLMWorkerPool(
    name="task_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=100,
    calls_per_minute=1000,
    input_tokens_per_minute=100_000,
    output_tokens_per_minute=10_000,
    temperature=0.2
)

# Optimizer LLM: 10 workers, careful generation
optimizer_llm = LLMWorkerPool(
    name="optimizer_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=10,
    calls_per_minute=100,
    input_tokens_per_minute=10_000,
    output_tokens_per_minute=1_000,
    temperature=0.7
)
```

### 3. Create Initial Prompt

```python
from src.prompt_template_utils import PromptTemplate

skeleton = """
Evaluation Prompt for LLM Summary Quality

Evaluates a summary based on multiple criteria with 1-5 scoring.
Your output must be strictly a JSON format like this:

{
  "scores": {
    "fluency": 1|2|3|4|5,
    "coherence": 1|2|3|4|5
  }
}

Do NOT include any other component other than the JSON format.
"""

instructions = {task.task_name: task.task_instruction for task in tasks}

initial_prompt = PromptTemplate.of(
    "multi",
    tasks=tasks,
    instruction=instructions,
    skeleton=skeleton
)
```

### 4. Configure and Run Algorithm

```python
from src.algorithm import OPRO
from src.data_input import Dataset

# Create OPRO algorithm
opro = OPRO(
    task_llm=task_llm,
    optimizer_llm=optimizer_llm,
    loss_llm=None,  # OPRO doesn't use textual feedback
    tasks=tasks,
    steps=5,
    batch_size=100,
    loss_batch_size=25,
    gradient_batch_size=2,
    k=3,  # Top-3 trajectory tracking
    task_losses={
        "fluency": "accuracy",
        "coherence": "accuracy"
    }
)

# Load dataset
dataset = Dataset.get_subclass("SummEval")

# Run optimization
results = opro.train(dataset, initial_prompt, output_dir="my_experiment")

# Access results
print(f"Final prompt: {results['final_prompt'].to_str()}")
print(f"Results saved to: {results['output_dir']}")
```

### 5. Analyze Results

After training, outputs are saved to the specified directory:

```
outputs/20250118_143022/
├── run.jsonl              # Step-by-step logs (one JSON per line)
├── summary.json           # Run summary with config and metadata
└── prompts/              # All prompts as text files
    ├── step_0_old.txt
    ├── step_0_new.txt
    ├── step_1_old.txt
    └── ...
```

## Extending the Framework

### Creating Custom Loss Computers

```python
from src.loss_computer import LossComputer

class CustomLossComputer(LossComputer):
    aliases = ["custom", "my-loss"]
    
    def compute(self, predictions, ground_truths, tasks, llm_pool, batch_size, **kwargs):
        # Your custom logic here
        result = {}
        for task in tasks:
            # Compute feedback for this task
            feedback = self._compute_feedback(predictions, ground_truths, task)
            result[task.task_name] = [feedback]
        return result
```

### Creating Custom Gradient Computers

```python
from src.gradient_computer import GradientComputer

class CustomGradientComputer(GradientComputer):
    aliases = ["custom-grad"]
    
    def compute(self, feedbacks, prompt_template, tasks, llm_pool, batch_size, **kwargs):
        # Your custom gradient generation logic
        result = {}
        for task_key, feedback_list in feedbacks.items():
            # Generate gradients from feedbacks
            gradient = self._generate_gradient(feedback_list)
            result[task_key] = [gradient]
        return result
```

### Creating Custom Optimizers

```python
from src.prompt_optimizer import PromptOptimizer

class CustomOptimizer(PromptOptimizer):
    aliases = ["custom-opt"]
    
    def optimize(self, gradients, current_prompt, tasks, llm_pool, **kwargs):
        # Your custom optimization logic
        new_instructions = self._update_instructions(gradients, current_prompt)
        return self._create_new_prompt(new_instructions, tasks, current_prompt)
```

### Creating Custom Algorithms

```python
from src.algorithm import PromptAlgorithm

class MyAlgorithm(PromptAlgorithm):
    aliases = ["my-algo"]
    
    # Configure components
    loss_computer = {"name": "custom"}
    gradient_computer = {"name": "custom-grad"}
    prompt_optimizer = {"name": "custom-opt"}
    
    def _get_algorithm_context(self, step):
        # Return algorithm-specific context
        return {"custom_state": self.custom_state}
    
    def _update_state(self, step, feedbacks, gradients, new_prompt):
        # Update algorithm-specific state
        self.custom_state.update(feedbacks)
```

## Configuration

### Component Configuration

All components are configured via dictionaries with a `"name"` key:

```python
opro = OPRO(
    task_predictor={"name": "standard"},
    loss_computer={"name": "opro"},
    gradient_computer={"name": "opro"},
    prompt_optimizer={"name": "opro"},
    # ... other config
)
```

### Parallel Configurations

Run multiple configurations in parallel:

```python
configs = [
    {
        "batch_size": 50,
        "loss_batch_size": 10,
        "gradient_batch_size": 2
    },
    {
        "batch_size": 100,
        "loss_batch_size": 25,
        "gradient_batch_size": 5
    }
]

# Run all configurations
results = []
for config in configs:
    opro = OPRO(**config, task_llm=task_llm, ...)
    result = opro.train(dataset, initial_prompt)
    results.append(result)
```

## Testing

Run all tests:

```bash
pytest test/ -v
```

Run specific test suites:

```bash
# Data structures
pytest test/test_data_structures.py -v

# Integration tests (requires OPENROUTER_API_KEY)
pytest test/test_opro_integration.py -v
```

## Project Structure

```
PromptMOO/
├── src/
│   ├── data_structures.py      # Immutable data classes
│   ├── llm_workers.py           # LLM worker pools with Concurry
│   ├── task_predictor.py        # Step 1: Prediction
│   ├── loss_computer.py         # Step 2: Loss/feedback computation
│   ├── gradient_computer.py     # Step 3: Gradient generation
│   ├── prompt_optimizer.py      # Step 4: Prompt optimization
│   ├── observability.py         # Logging and output
│   ├── algorithm.py             # Main algorithm loop
│   ├── prompt_template_utils.py # Prompt templates
│   ├── prompt_trajectory.py     # OPRO trajectory tracking
│   └── data_input.py            # Dataset loading
├── test/
│   ├── test_data_structures.py
│   ├── test_opro_integration.py
│   └── ...
├── expt/
│   ├── dataset/                # Dataset implementations (SummEval, WildGuard, BRIGHTER)
│   ├── SummEval/               # Prepared SummEval train/test parquet files
│   ├── WildGuard/              # Prepared WildGuard train/test parquet files
│   └── BRIGHTER/               # Prepared BRIGHTER train/test parquet files
├── outputs/                     # Generated during runs
└── pyproject.toml               # Packaging and dependencies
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
5. Ensure all tests pass before submitting

## License

See LICENSE file.

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{promptmoo2025,
  title={PromptMOOSe: Multi-Objective Prompt Optimization Framework},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/PromptMOO}
}
```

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
