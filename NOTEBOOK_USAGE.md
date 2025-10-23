# Using PromptMOO in Jupyter Notebooks

This guide explains how to properly use PromptMOO in Jupyter notebooks to avoid Registry conflicts.

## The Problem

When you re-run notebook cells that import PromptMOO modules, Python tries to re-register classes with Morphic's Registry, which can cause `"Key X is already registered"` errors.

## Solution 1: Use Module Reloading (Recommended for Development)

```python
# Cell 1: Setup (run once)
import sys
sys.path.append('/Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/src/')

import os
from dotenv import load_dotenv
load_dotenv("../_env")

# Cell 2: Import with reload helper
from prompt_moo.notebook_utils import reload_prompt_moo_modules, clear_worker_pools

# Reload all modules to clear Registry state
reload_prompt_moo_modules()

# Now import normally
from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
from prompt_moo.tasks_utils import Task
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.data_input import Dataset

# Cell 3: Create LLM pools and run
task = Task(
    task_name="fluency",
    task_description="Rate fluency 1-5",
    task_instruction="Check grammar and clarity"
)

task_llm = LLMWorkerPool(
    name="task_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=10
)

optimizer_llm = LLMWorkerPool(
    name="optimizer_llm",
    worker_class="openrouter",
    model_name="meta-llama/llama-3.1-8b-instruct",
    api_key=os.getenv("OPENROUTER_API_KEY"),
    max_workers=5
)

initial_prompt = PromptTemplate.of(
    "multi",
    skeleton="Evaluate the summary. Output JSON with scores 1-5.",
    instruction={"fluency": task.task_instruction},
    tasks=[task]
)

# Cell 4: Run OPRO
opro = OPRO(
    name="my_opro",
    task_llm=task_llm,
    optimizer_llm=optimizer_llm,
    tasks=[task],
    initial_prompt_template=initial_prompt,
    steps=5,
    batch_size=10,
    k=3,
    task_losses={"fluency": "accuracy"}
)

dataset = Dataset.get_subclass("SummEval")
results = opro.train(dataset)
print(f"Best prompt: {results['final_prompt'].template}")

# Cell 5: Cleanup (run when done)
clear_worker_pools(task_llm, optimizer_llm)
```

## Solution 2: Restart Kernel (Simplest)

If you're not actively developing and just want to run the code once:

1. **Restart Kernel** (`Kernel > Restart` in Jupyter menu)
2. **Run All Cells** (`Cell > Run All`)

This ensures a clean state without any Registry conflicts.

## Solution 3: Use Context Managers (Best for Production)

```python
# Automatically cleanup worker pools
with task_llm._pool as pool1, optimizer_llm._pool as pool2:
    opro = OPRO(...)
    results = opro.train(dataset)
# Pools automatically stopped here
```

## Common Errors

### "Key openrouter is already registered"

**Cause**: Module was imported multiple times without reloading

**Fix**: Use `reload_prompt_moo_modules()` before importing, or restart kernel

### "Worker initialization failed"

**Cause**: Worker pool wasn't cleaned up from previous run

**Fix**: Use `clear_worker_pools()` or restart kernel

### "ValidationError" during LLMWorkerPool creation

**Cause**: Previous worker pool is still running

**Fix**: Stop previous pools with `clear_worker_pools()` before creating new ones

## Best Practices

1. **Always reload modules** when developing:
   ```python
   from prompt_moo.notebook_utils import reload_prompt_moo_modules
   reload_prompt_moo_modules()
   ```

2. **Clean up worker pools** when done:
   ```python
   from prompt_moo.notebook_utils import clear_worker_pools
   clear_worker_pools(task_llm, optimizer_llm)
   ```

3. **Restart kernel** before production runs to ensure clean state

4. **Use small `steps` and `batch_size`** during development for faster iteration

5. **Check environment variables** are set:
   ```python
   import os
   assert os.getenv("OPENROUTER_API_KEY"), "OPENROUTER_API_KEY not set!"
   ```

