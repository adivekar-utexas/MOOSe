# PromptMOO CLI

Generate separate dataset, prompt and main configurations (generation is offline):

```powershell
promptmoo gen-dataset-cfg --file --path expt\configs\dataset.yaml
promptmoo gen-prompt-cfg --path expt\configs\prompts.yaml
promptmoo gen-algo-cfg --opro --path expt\configs\main.yaml --dataset-path dataset.yaml --initial-prompt-path prompts.yaml
```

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
  eval_metrics: [accuracy]
  eval_size: null
  seed: 42
dataset: dataset.yaml
prompt: prompts.yaml
run:
  output_dir: outputs/run
  verbosity: 1
```

Fill model names and task metadata before training. The dataset document contains
`dataset` and nonempty `task_losses` mappings; the prompt document contains a
`prompt` mapping with the existing integer-keyed `initial_instruction` library.
Saved prompt JSON artifacts may also be used as the main `prompt` path.

```powershell
promptmoo train expt\configs\main.yaml --train.steps 5
promptmoo train expt\configs\main.yaml --train.task-llm.max-tokens 4096
promptmoo eval expt\configs\main.yaml --eval.prompts-to-eval '["a5defc","best"]' --eval.eval-metrics '["accuracy","mae"]'
promptmoo eval expt\configs\main.yaml --run.output-dir outputs\other --eval.prompts-to-eval a5defc,best
promptmoo export-prompt --cfg-path expt\configs\main.yaml --ids '["a5defc","best"]' --location exported.yaml
```

Morphic's inherited `Typed.parse_cli_args()` handles types, nested JSON and leaf patches.
Both underscore and dashed nested flag spellings are accepted. Precedence is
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
and evaluates all selected IDs on that shared sample. `eval_size` is a positive
fraction <= 1 or an integral count; null selects the full split. Metrics default
to `[accuracy]`. Saved six-character lowercase hash prompt IDs and `best` resolve timestamped
prompt artifacts. Integer-ID legacy runs are explicitly unsupported.

The former `--algo <file>`, `--config-path`, top-level training/evaluation flags,
and `algorithm:` YAML layout are removed. Use `--help` for each command.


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
Files use `prompts/prompt_<YYYYMMDDHHMMSS>_id_<id>.json`, with **local time at
first save**, retained on reuse. The artifact stores `prompt_id` and `created_at`;
summaries, best/final selection, evaluation and exports preserve that ID.
Integer-ID run artifacts and integer evaluation/export selections are rejected;
there is no legacy compatibility. Numeric seed-library keys in newly authored
prompt configs are not saved artifact IDs. Exported libraries retain hash keys
and can be used directly as training input.
