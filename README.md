# MOOSe

**Multi-Objective Tuning of Decision Model Questions and Label Definitions for Rubric-Based Judging**

[![PyPI](https://img.shields.io/pypi/v/prompt-moose.svg)](https://pypi.org/project/prompt-moose/)
[![Hugging Face Dataset](https://img.shields.io/badge/Dataset-adivekar%2FMOOSe-ffd21e?logo=huggingface&logoColor=000)](https://huggingface.co/datasets/adivekar/MOOSe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

MOOSe tunes the questions and label definitions that a judge uses to score responses. Give it labeled examples and an initial rubric, and it searches for a prompt that better matches your labels across multiple criteria. You can run the same workflow with a coding agent or directly from the command line.

![MOOSe architecture from the system-demo paper: four numbered workflow steps (Configure with `moose init`, Optimize with `moose train`, Select with `moose eval`, Deploy with `moose infer`), the artifacts each step reads and writes (config YAML, saved rubrics, optimized rubric), and the model calls behind them, which go through a parallel LM gateway to a task model that is either a typed decision model or a generative LLM. Each criterion returns a label distribution with a confidence rather than a single label, and Deploy writes one verdict per criterion.](figures/architecture.png)

## Installation

Requires Python 3.11–3.13.

```bash
python -m pip install prompt-moose              # CLI
python -m pip install 'prompt-moose[analysis]'  # optional plotting dependencies
python -m pip install 'prompt-moose[dev]'       # development and test dependencies
```

## Usage

Both examples use [NVIDIA HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) to tune a TextGrad judge for five ratings: helpfulness, correctness, coherence, complexity, and verbosity. Set `OPENROUTER_API_KEY` in your environment before running the example. Training and evaluation make billable model calls.

### Agent UX

From your project directory, run `moose agents init`. It writes `AGENTS.md` at the project root, `.agents/skills/prompt-moose/SKILL.md`, and the bundled reference at `.agents/skills/prompt-moose/references/COMMANDS.md`. The setup itself is offline and does not launch an agent.

```bash
moose agents init
claude -p "Read AGENTS.md and the MOOSe skill. Use moose to optimize a judge prompt for nvidia/HelpSteer2 with TextGrad. Predict helpfulness, correctness, coherence, complexity, and verbosity. For each model role use openrouter/deepseek/deepseek-v4.1-flash with api_base null and api_key_name OPENROUTER_API_KEY. Run three training steps, evaluate the saved selection on held-out data, plot per-task MAE, and stop. If blocked, report the error without starting a server or changing permissions."
```

Give the same prompt to Codex or OpenCode from that directory. The agent can create the YAML files, run `moose`, and plot results from the saved evaluation data. You can also do those steps yourself below.

### CLI usage

Generate the three files offline. Here `--path` is the **output** file to create.

```bash
moose init dataset --hf --path expt/configs/data/dataset.yaml
moose init prompt --path expt/configs/rubric/prompts.yaml
moose init expt --textgrad --path expt/configs/algo/main.yaml \
  --dataset-path ../data/dataset.yaml --initial-prompt-path ../rubric/prompts.yaml
```

**Dataset (`expt/configs/data/dataset.yaml`).** Use the [complete HelpSteer2 dataset YAML](expt/configs/data/help2steer_dataset.yaml) in place of the generated template. It declares `prompt` and `response` as inputs and all five ratings as ordinal integers from 0 to 4. Its source block reads:

```yaml
# Excerpt from dataset.yaml
dataset:
  mode: huggingface
  name: HelpSteer2
  input_cols: [prompt, response]
  setup:
    hf_id: nvidia/HelpSteer2
    hf_config: default
    split_map: {train: train, test: validation}
```

MOOSe holds out part of the Hub training split for prompt selection. The Hub `validation` split serves as the separate test set here.

**Prompt (`expt/configs/rubric/prompts.yaml`).** Use the [complete HelpSteer2 rubric](expt/configs/rubric/help2steer_prompts.yaml). Each seed contains an instruction and optional label descriptions for every task. Here is the helpfulness entry:

```yaml
# Excerpt from prompts.yaml
prompt:
  input_col_labels: {prompt: User Prompt, response: Assistant Response}
  initial_instruction:
    0:
      helpfulness:
        instructions: Rate how well the response helps the user with the prompt.
        criteria:
          "0": Does not help address the prompt.
          "4": Provides excellent help and fully addresses the relevant needs.
```

**Experiment (`expt/configs/algo/main.yaml`).** Replace the generated main file with the example below. The `dataset` and `prompt` paths are relative to `main.yaml`, so other experiments can reuse either file. `run.output_dir` is relative to where you run `moose`.

```yaml
name: textgrad
dataset: data/dataset.yaml
prompt: prompts/prompts.yaml
train:
  steps: 3
  batch_size: 4
  val_size: 16
  validation_metric: mae
  task_llm: &model
    name: openrouter/deepseek/deepseek-v4.1-flash
    api_key_name: OPENROUTER_API_KEY
  loss_llm: *model
  gradient_llm: *model
  optimizer_llm: *model
eval: {metrics: [mae], size: 25}
run: {output_dir: outputs/helpsteer2}
```

```bash
moose train expt/configs/algo/main.yaml
moose eval expt/configs/algo/main.yaml --eval.prompts best_macro
moose infer expt/configs/algo/main.yaml --id a5defc --data inputs.parquet
```

`train` writes the run summary, prompt library, and step logs. `eval` measures the selected prompt on labeled test rows. For `infer`, replace `a5defc` with the six-character ID in `run_summary.json` and provide a CSV or Parquet file with `prompt` and `response`; no labels are needed.

To reuse the selected TextGrad rubric, set `prompt: ../outputs/helpsteer2/best_macro.yaml` in a new experiment YAML under `expt/configs/algo/`. Set a new `run.output_dir` before training again.

**Paper experiments.** The [experiment settings](expt/configs/algo/), [dataset definitions](expt/configs/data/), and [starting rubrics](expt/configs/rubric/) are already separate. The [experiment runners](expt/scripts/) show how to pair them; start with the [family runner](expt/scripts/run_family.sh). Check model IDs and credentials before running those configurations. For flags and artifact details, see the [command reference](src/prompt_moose/cli/COMMANDS.md).

## Experimental Data

All experimental runs and evolved rubrics are published as an ungated Parquet dataset on Hugging Face at [`adivekar/MOOSe`](https://huggingface.co/datasets/adivekar/MOOSe) (8 subsets, 13 splits, 1.90M rows, 166.9 MB):

<a href="https://huggingface.co/datasets/adivekar/MOOSe">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="figures/hf-dataset-card-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="figures/hf-dataset-card.svg">
    <img alt="Hugging Face Dataset: adivekar/MOOSe — 144 optimization runs, 3,469 evolved rubrics (MOOSe v2 YAML), unified train/validation/test invocations, optimizer traces, and reconstruct.py (Parquet, 8 subsets, 13 splits, 166.9 MB, 1.90M rows, MIT)" src="figures/hf-dataset-card.svg" width="600">
  </picture>
</a>

The release includes 144 optimization runs (3 task models × 4 algorithms × 4 benchmarks × 3 seeds), all 3,469 evolved rubrics (portable MOOSe v2 YAML), unified `train`/`validation`/`test` task-model invocations with per-task class probabilities, optimizer LLM traces, TextGrad backward-pass traces, EmoPrompt fronts, Pareto hypervolume samples, and a SHA-256 `samples_index`.

Raw third-party benchmark inputs are not redistributed in this repository or on Hugging Face. To rejoin the released artifacts with the official upstream datasets byte-for-byte, use the standalone script shipped inside the dataset repo:

- **Reconstruction script:** [`reconstruct.py` on Hugging Face](https://huggingface.co/datasets/adivekar/MOOSe/blob/main/reconstruct.py) (re-hydration instructions, upstream split mappings, and the full redaction map are documented in the [Hugging Face Dataset Card](https://huggingface.co/datasets/adivekar/MOOSe))
- **AAFAQ preparation script:** [`expt/prepare_aafaq.py`](expt/prepare_aafaq.py)
- **Dataset builder script:** [`expt/build_hf_dataset.py`](expt/build_hf_dataset.py)

## Algorithm Catalog

| Algorithm | How it proposes edits | What to evaluate |
|---|---|---|
| OPRO (`opro`) | Uses a history of prompts and numeric scores to propose candidates. | `best_macro`: the highest-scoring prompt in the validation-ranked history. |
| GPO (`gpo`) | Uses a scored prompt history and an edit budget. Textual feedback is optional. | `best_macro`: the highest-scoring prompt in the validation-ranked history. |
| TextGrad (`textgrad`) | By default, writes critiques and edit suggestions per task, then updates the rubric jointly. | `best_macro`: the final accepted prompt. The default validation gate uses MAE. |
| EmoPrompt (`emoprompt`) | Crosses over and mutates prompts, keeping a population rather than a single winner. | `final_front`: the saved non-dominated prompts evaluated as an ensemble. |

Each task declares its label column and output type, such as binary, categorical, ordinal integer, ordered string labels, or a bounded numeric score. Tasks can use different output types and loss metrics in the same rubric. For example, pair a binary safety judgment with a 0–4 helpfulness rating.

## Design Principles

- **Keep the rubric portable.** Reuse the same dataset and starting rubric across experiments, or take a saved rubric into another run without an export step.
- **Separate selection from reporting.** Use validation data to compare prompts; reserve test data for reporting. Pareto group evaluation follows the same separation.
- **Keep the evidence.** Run artifacts show what the judge predicted, what feedback the optimizer saw, and how the rubric changed.
- **Use the same workflow with or without an agent.** Agents call the same CLI and produce the same artifacts you get from running it directly.

## Contributing

Open an [issue](https://github.com/adivekar-utexas/MOOSe/issues) with a minimal reproduction, or submit a pull request with tests for the changed behavior. Never include API keys or private data in configs or logs you share.

## License

MOOSe is free forever under the [MIT License](LICENSE). Hosted model providers may charge for API calls.

If you use MOOSe in your research, please [cite it](#cite-moose).

## Cite MOOSe

```bibtex
@software{moose2026,
  title={MOOSe: Multi-Objective Tuning of Decision Model Questions and Label Definitions for Rubric-Based Judging},
  author={Divekar, Abhishek and Darshan, Parth},
  year={2026},
  url={https://github.com/adivekar-utexas/MOOSe}
}
```
