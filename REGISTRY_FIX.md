# Registry Conflict Fix

## Problem

When running PromptMOO code in Jupyter notebooks, you encountered this error:

```
RuntimeError: "Worker initialization failed: 'Key openrouter is already registered to subclass OpenRouterLLMWorker; registering multiple subclasses to the same key is not permitted.'"
```

## Root Cause

Morphic's `Registry` maintains a global mapping of class aliases to classes. When you:
1. Import a module containing Registry classes
2. Re-run the notebook cell
3. Python reimports the module
4. Classes try to re-register with the same alias

This causes a conflict because the Registry sees it as attempting to register the same key twice.

## Solution Applied

### 1. Added `_allow_subclass_override = True` to All Registry Classes

This flag tells Morphic's Registry to allow re-registration of classes with the same alias. We added it to:

- ✅ `LLMWorker` (base class)
- ✅ `OpenRouterLLMWorker`
- ✅ `PromptAlgorithm`
- ✅ `OPRO`
- ✅ `Dataset`
- ✅ `GradientComputer`
- ✅ `LossComputer`
- ✅ `PromptOptimizer`
- ✅ `PromptTemplate`
- ✅ `TaskPredictor`

### 2. Created Notebook Helper Utilities

Created `/Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/src/prompt_moo/notebook_utils.py` with:

- **`reload_prompt_moo_modules()`**: Reloads all PromptMOO modules to clear Registry state
- **`clear_worker_pools(*pools)`**: Stops and cleans up LLMWorkerPool instances

### 3. Updated Runner.ipynb

Updated the notebook to use the helper utilities:

```python
# Before imports
from prompt_moo.notebook_utils import reload_prompt_moo_modules, clear_worker_pools
reload_prompt_moo_modules()

# Then import normally
from prompt_moo.algorithm import OPRO
# ...

# After use, cleanup
clear_worker_pools(task_llm, optimizer_llm)
```

## How to Use

### For Notebook Development

```python
# Cell 1: Setup paths and environment
import sys
sys.path.append('/path/to/PromptMOO/src/')
import os
from dotenv import load_dotenv
load_dotenv("../_env")

# Cell 2: Reload and import (safe to re-run)
from prompt_moo.notebook_utils import reload_prompt_moo_modules
reload_prompt_moo_modules()

from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
# ... other imports ...

# Cell 3: Create instances and run
task_llm = LLMWorkerPool(...)
# ... rest of code ...

# Cell 4: Cleanup
from prompt_moo.notebook_utils import clear_worker_pools
clear_worker_pools(task_llm, optimizer_llm)
```

### For Production Scripts

Production scripts don't need the reload utilities - just import normally:

```python
from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
# ...
```

The `_allow_subclass_override = True` ensures no conflicts even if modules are imported multiple times.

## Why This Works

1. **`_allow_subclass_override = True`**: Tells Morphic to allow re-registration, which is safe for notebooks where cells are re-run frequently.

2. **`reload_prompt_moo_modules()`**: Uses Python's `importlib.reload()` to reload all modules, clearing the old class definitions and creating fresh ones.

3. **`clear_worker_pools()`**: Ensures Concurry worker pools are properly stopped before creating new ones, preventing resource leaks.

## Alternative: Restart Kernel

If you don't want to use the reload utilities, you can always:

1. **Restart Kernel** (Kernel > Restart in Jupyter menu)
2. **Run All Cells** (Cell > Run All)

This gives you a completely clean state but takes longer.

## Testing the Fix

Run the notebook:

```bash
cd /Users/adivekar/workplace/multitask-llm-as-a-judge/PromptMOO/expt/
jupyter notebook Runner.ipynb
```

You should be able to:
- ✅ Run all cells successfully
- ✅ Re-run Cell 2 multiple times without errors
- ✅ Create LLMWorkerPool instances without conflicts
- ✅ See reload messages: "✓ Reloaded prompt_moo.XXX"

## Files Changed

1. **All Registry classes**: Added `_allow_subclass_override = True`
   - `src/prompt_moo/llm_workers.py`
   - `src/prompt_moo/algorithm.py`
   - `src/prompt_moo/data_input.py`
   - `src/prompt_moo/gradient_computer.py`
   - `src/prompt_moo/loss_computer.py`
   - `src/prompt_moo/prompt_optimizer.py`
   - `src/prompt_moo/prompt_template_utils.py`
   - `src/prompt_moo/task_predictor.py`

2. **New files**:
   - `src/prompt_moo/notebook_utils.py`: Helper utilities for notebooks
   - `NOTEBOOK_USAGE.md`: Detailed usage guide
   - `REGISTRY_FIX.md`: This file

3. **Updated**:
   - `expt/Runner.ipynb`: Added reload and cleanup cells

## Benefits

- ✅ No more Registry conflicts in notebooks
- ✅ Can re-run cells freely during development
- ✅ Proper cleanup of worker pools
- ✅ Works in both notebooks and scripts
- ✅ No impact on production code

