# Quick Start: Using PromptMOO in Notebooks

## The Problem You Had

You tried to run `Runner.ipynb` and got:

```
RuntimeError: "Worker initialization failed: 'Key openrouter is already registered...'"
```

## The Solution ✅

**This has been fixed!** You can now use PromptMOO in Jupyter notebooks without Registry conflicts.

## Quick Start (3 Steps)

### Step 1: Setup Environment

```python
# Cell 1
import sys
sys.path.append('/Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/src/')

import os
from dotenv import load_dotenv
load_dotenv("../_env")
```

### Step 2: Import with Reload

```python
# Cell 2 - Safe to re-run!
from prompt_moo.notebook_utils import reload_prompt_moo_modules
reload_prompt_moo_modules()

from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
from prompt_moo.tasks_utils import Task
from prompt_moo.prompt_template_utils import PromptTemplate
from prompt_moo.data_input import Dataset
```

### Step 3: Run Your Code

```python
# Cell 3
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
```

## Verification

Run the test script to verify everything works:

```bash
cd /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO
python test_registry_fix.py
```

You should see:
```
✓ ALL TESTS PASSED!
```

## What Was Fixed

1. ✅ Added `_allow_subclass_override = True` to all Registry classes
2. ✅ Created `reload_prompt_moo_modules()` helper for notebooks
3. ✅ Created `clear_worker_pools()` for cleanup
4. ✅ Updated `Runner.ipynb` with proper imports

## Need Help?

See comprehensive documentation:
- **NOTEBOOK_USAGE.md** - Detailed usage guide
- **REGISTRY_FIX.md** - Technical explanation
- **REGISTRY_FIX_SUMMARY.md** - Complete summary

## Common Issues

### Still seeing errors?

**Solution:** Restart Jupyter kernel and run all cells in order.

### Want to re-run cells?

**Solution:** Always use `reload_prompt_moo_modules()` before imports.

### Worker pool issues?

**Solution:** Add cleanup cell:
```python
from prompt_moo.notebook_utils import clear_worker_pools
clear_worker_pools(task_llm, optimizer_llm)
```

## That's It!

You're ready to use PromptMOO in Jupyter notebooks. Happy optimizing! 🚀

