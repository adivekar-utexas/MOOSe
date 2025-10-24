# Verbosity System Implementation

## Overview

A comprehensive verbosity system has been implemented across the entire PromptMOO codebase to control logging output at 4 levels:

- **0 (Silent)**: No output at all
- **1 (Default)**: Progress bar + basic completion messages
- **2 (Detailed)**: All print statements enabled, step-by-step logging
- **3 (Debug)**: Includes all LLM input/output logging (first 500 chars of each prompt/response)

## Usage

### Setting Verbosity

When creating an algorithm runner, simply add the `verbosity` parameter:

```python
from prompt_moo.algorithm import OPRO, GPO, TextGrad

# Silent mode - no output
algorithm = OPRO.of(
    name="my_experiment",
    verbosity=0,  # Silent
    # ... other parameters
)

# Default mode - progress bar + basic messages
algorithm = GPO.of(
    name="my_experiment",
    verbosity=1,  # Default
    # ... other parameters
)

# Detailed mode - all step logging
algorithm = TextGrad.of(
    name="my_experiment",
    verbosity=2,  # Detailed
    # ... other parameters
)

# Debug mode - includes LLM I/O
algorithm = OPRO.of(
    name="my_experiment",
    verbosity=3,  # Debug with LLM I/O
    # ... other parameters
)
```

## Implementation Details

### 1. Algorithm Level (`algorithm.py`)

Added `verbosity: int = 1` parameter to `PromptAlgorithm` base class:

- **Verbosity 0**: Disables all output including progress bar
- **Verbosity 1**: Shows progress bar and final completion message
- **Verbosity 2**: Enables all step-by-step logging:
  - "Step 1: Predicting..."
  - "Step 2: Computing losses..."
  - "Step 3: Computing gradients..."
  - "Step 4: Optimizing prompt..."
  - "Evaluating at step X..."
  - Current prompt display

### 2. LLM Worker Pool (`llm_workers.py`)

Updated `LLMWorkerPool.call_batch()` to accept `verbosity` parameter:

- **Verbosity 3**: Logs all LLM inputs and outputs
  - Shows prompt number and first 500 characters
  - Shows response number and first 500 characters
  - Includes LLM pool name for context

Example output at verbosity=3:
```
[task_llm] Sending 5 prompts to LLM:
  Prompt 1:
  You are tasked with...
  
[task_llm] Received 5 responses from LLM:
  Response 1:
  {"sentiment": "positive"...
```

### 3. Task Predictor (`task_predictor.py`)

- Abstract `predict()` method accepts `verbosity: int = 1`
- `StandardTaskPredictor` passes verbosity to LLM calls
- No direct logging (handled by LLMWorkerPool)

### 4. Loss Computer (`loss_computer.py`)

All loss computer implementations accept `verbosity` parameter:

- `TaskLevelLossComputer`: Passes verbosity to textual feedback LLM calls
- `OPROLossComputer`: Accepts parameter (no LLM calls)
- `GPOLossComputer`: Passes verbosity to textual feedback LLM calls
  - **Verbosity 2**: Prints loss functions configuration
- `TextGradLossComputer`: Passes verbosity to textual feedback LLM calls
  - **Verbosity 2**: Prints when task not found

### 5. Gradient Computer (`gradient_computer.py`)

All gradient computer implementations accept `verbosity` parameter:

- `StandardGradientComputer`: Passes verbosity through parallel tasks
- `OPROGradientComputer`: Accepts parameter (no LLM calls)
- `GPOGradientComputer`: Passes verbosity through parallel tasks
- `TextGradGradientComputer`: Passes verbosity through parallel tasks

All implementations that use LLM pass verbosity to `llm_pool.call_batch()`.

### 6. Prompt Optimizer (`prompt_optimizer.py`)

Base `PromptOptimizer.optimize()` method accepts `verbosity` parameter and passes it to LLM calls:

- All optimizer implementations inherit this behavior
- `OPROOptimizer`, `GPOOptimizer`, `TextGradOptimizer` all use the base implementation

## Verbosity Level Summary

| Level | Progress Bar | Basic Messages | Step Logging | LLM I/O |
|-------|--------------|----------------|--------------|---------|
| 0     | ✗            | ✗              | ✗            | ✗       |
| 1     | ✓            | ✓              | ✗            | ✗       |
| 2     | ✓            | ✓              | ✓            | ✗       |
| 3     | ✓            | ✓              | ✓            | ✓       |

## Example Output

### Verbosity 0 (Silent)
```
[No output]
```

### Verbosity 1 (Default)
```
Output directory: outputs/OPRO_gsm8k_experiment_20250124_143022
Training: 100%|████████████████████| 10/10 [00:45<00:00,  4.5s/it]

Training complete! Results saved to: outputs/OPRO_gsm8k_experiment_20250124_143022
```

### Verbosity 2 (Detailed)
```
Output directory: outputs/OPRO_gsm8k_experiment_20250124_143022
Training: 100%|████████████████████| 10/10 [00:45<00:00,  4.5s/it]

===== Step 1/10 =====
Step 1: Predicting with 16 samples...
  Generated 16 predictions
Step 2: Computing losses...
  Computed feedbacks for 2 tasks
Step 3: Computing gradients...
  Computed gradients for 2 tasks
Step 4: Optimizing prompt...
  Generated new prompt
Current prompt: [prompt text here]
Evaluating at step 0...
Evaluating 50 samples using standard predictor
Generated 50 predictions.
  Evaluation complete

===== Step 2/10 =====
...

Training complete! Results saved to: outputs/OPRO_gsm8k_experiment_20250124_143022
```

### Verbosity 3 (Debug)
Same as Verbosity 2, but includes LLM I/O logging:
```
[task_llm] Sending 16 prompts to LLM:
  Prompt 1:
  You are tasked with sentiment analysis. Given the following text, predict the sentiment...

[task_llm] Received 16 responses from LLM:
  Response 1:
  {"sentiment": "positive", "confidence": 0.95}...

[gradient_llm] Sending 1 prompts to LLM:
  Prompt 1:
  You are given feedback on the performance of a task: sentiment_analysis...

[gradient_llm] Received 1 responses from LLM:
  Response 1:
  The model is performing well on positive sentiment but needs improvement...
```

## Testing

To test the verbosity system, run experiments with different levels:

```python
# Test silent mode
result = algorithm.of(verbosity=0).train(dataset, initial_prompt)

# Test default mode
result = algorithm.of(verbosity=1).train(dataset, initial_prompt)

# Test detailed mode
result = algorithm.of(verbosity=2).train(dataset, initial_prompt)

# Test debug mode with LLM I/O
result = algorithm.of(verbosity=3).train(dataset, initial_prompt)
```

## Benefits

1. **Production Runs**: Use `verbosity=0` for silent execution in batch jobs
2. **Monitoring**: Use `verbosity=1` for tracking progress without clutter
3. **Debugging**: Use `verbosity=2` for understanding algorithm steps
4. **Deep Debugging**: Use `verbosity=3` to inspect LLM interactions

## Using Verbosity in Runner Functions

The `runner.py` module provides convenient wrapper functions that accept the `verbosity` parameter:

### run_algorithm()
```python
from expt.runner import run_algorithm
from prompt_moo.data_input import Dataset

dataset = Dataset.of("WildGuard", data_dir="./data")
results = run_algorithm(
    dataset=dataset,
    algo_name="gpo",
    run_name="run1",
    llm="llama3.1",
    verbosity=2,  # Detailed logging
)
```

### run_single_task() (Legacy)
```python
from expt.runner import run_single_task

results = run_single_task(
    dataset_name="WildGuard",
    algo_name="opro",
    task=my_task,
    initial_prompt=initial_prompt,
    llm="llama3.1",
    verbosity=0,  # Silent mode
)
```

### AlgorithmRunner.run()
```python
from expt.runner import AlgorithmRunner

runner = AlgorithmRunner.options(mode="ray").init()
future = runner.run(
    dataset=dataset,
    algo_name="textgrad",
    run_name="run1",
    llm="qwen3",
    verbosity=3,  # Debug mode with LLM I/O
)
results = future.result()
```

## Files Modified

1. `src/prompt_moo/algorithm.py` - Added verbosity parameter and progress bar control
2. `src/prompt_moo/llm_workers.py` - Added LLM I/O logging at verbosity=3
3. `src/prompt_moo/task_predictor.py` - Pass verbosity through predict()
4. `src/prompt_moo/loss_computer.py` - Pass verbosity to all LLM calls
5. `src/prompt_moo/gradient_computer.py` - Pass verbosity to all LLM calls
6. `src/prompt_moo/prompt_optimizer.py` - Pass verbosity to LLM calls
7. `expt/runner.py` - Added verbosity parameter to run_algorithm(), run_single_task(), and AlgorithmRunner.run()

