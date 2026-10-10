# Train/eval CLI (implemented)

Training and saved-prompt evaluation are available independently through the
CLI and Python. Existing Morphic YAML generation remains unchanged.

```bash
promptmoo train --dataset "my_dataset.yaml" --algo "my_gpo_params.yaml" --algo.initial_prompt "my_initial_prompts.json"
promptmoo eval --dir "path/to/run" --id 0 --metrics "[accuracy,mae]"
```

Training performs optimization and internal selection scoring only. Evaluation
is a separate operation, defaulting to the test split. CLI evaluation calls
`SingleRunContext.of("<algo_name>", run_dir=...).evaluate_prompt(prompt_id, metrics)`, resolves
credentials from stored environment-variable names, and writes
`evals/eval_prompt_id_<id>.parquet`. See [README.md](README.md) for equivalent
end-to-end CLI and Python examples.
