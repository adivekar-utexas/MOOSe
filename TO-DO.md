# Future CLI (not implemented)

These commands are planned; this change adds only a Python evaluation API.
Existing Morphic YAML generation remains unchanged.

```bash
promptmoo train --dataset "my_dataset.yaml" --algo "my_gpo_params.yaml" --algo.initial_prompt "my_initial_prompts.json"
promptmoo eval --dir=<run-dir> --id=<prompt-id> --metrics=[...]
```

Training performs optimization and internal selection scoring only. Evaluation
is a separate operation, defaulting to the test split. Future CLI evaluation
should call `prompt_moo.evaluate_saved_prompt`, resolve credentials from stored
environment-variable names, and write `evals/eval_prompt_id_<id>.parquet`.
