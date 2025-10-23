# Registry Conflict Fix - Complete Summary

## Issue

When running `Runner.ipynb`, you encountered:

```
RuntimeError: "Worker initialization failed: 'Key openrouter is already registered to subclass OpenRouterLLMWorker; registering multiple subclasses to the same key is not permitted.'"
```

## Root Cause

Morphic's `Registry` pattern maintains a global mapping of aliases to classes. In Jupyter notebooks:
1. You import modules with Registry classes
2. You re-run the cell
3. Python tries to re-import the modules
4. Classes attempt to re-register with the same alias → **CONFLICT**

## Solution Implemented ✅

### 1. Added `_allow_subclass_override = True` to All Registry Classes

This flag permits re-registration of classes with the same alias, which is safe and necessary for interactive notebook development.

**Classes Updated:**
- ✅ `LLMWorker` (base)
- ✅ `OpenRouterLLMWorker`
- ✅ `PromptAlgorithm`
- ✅ `OPRO` 
- ✅ `Dataset`
- ✅ `TaskPredictor`
- ✅ `LossComputer`
- ✅ `GradientComputer`
- ✅ `PromptOptimizer`
- ✅ `PromptTemplate`

### 2. Created Notebook Utilities Module

**File:** `src/prompt_moo/notebook_utils.py`

**Functions:**
- `reload_prompt_moo_modules()`: Reloads all PromptMOO modules to clear Registry state
- `clear_worker_pools(*pools)`: Stops and cleans up LLMWorkerPool instances

### 3. Updated Runner.ipynb

Added module reload before imports to prevent Registry conflicts:

```python
# Reload modules to clear Registry state
from prompt_moo.notebook_utils import reload_prompt_moo_modules, clear_worker_pools
reload_prompt_moo_modules()

# Now safe to import
from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
# ... etc
```

Added cleanup cell at the end:

```python
# Cleanup: Stop worker pools when done
clear_worker_pools(task_llm, optimizer_llm)
```

### 4. Created Documentation

- **NOTEBOOK_USAGE.md**: Comprehensive guide for using PromptMOO in notebooks
- **REGISTRY_FIX.md**: Detailed explanation of the fix
- **REGISTRY_FIX_SUMMARY.md**: This file

## Verification ✅

All tests passed:

```bash
✓ First import successful
✓ Reload successful
✓ Second import successful
✓ All tests passed! Registry conflicts resolved.
```

```bash
✓ notebook_utils imported successfully
✓ Reloaded all 12 prompt_moo modules
✓ reload_prompt_moo_modules() executed
✓ clear_worker_pools() with no args executed
✓ All notebook_utils tests passed!
```

## How to Use Now

### In Notebooks (Development)

```python
# Cell 1: Setup
import sys
sys.path.append('/path/to/PromptMOO/src/')
import os
from dotenv import load_dotenv
load_dotenv("../_env")

# Cell 2: Import with reload (safe to re-run!)
from prompt_moo.notebook_utils import reload_prompt_moo_modules
reload_prompt_moo_modules()

from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
# ... other imports

# Cell 3: Create and use
task_llm = LLMWorkerPool(...)
opro = OPRO(...)
results = opro.train(dataset)

# Cell 4: Cleanup
from prompt_moo.notebook_utils import clear_worker_pools
clear_worker_pools(task_llm, optimizer_llm)
```

### In Scripts (Production)

No changes needed! Just import normally:

```python
from prompt_moo.algorithm import OPRO
from prompt_moo.llm_workers import LLMWorkerPool
# ... code ...
```

## Benefits

✅ **No more Registry conflicts** - Can re-run notebook cells freely
✅ **Proper cleanup** - Worker pools are properly stopped
✅ **Better DX** - Clear error messages and helper utilities
✅ **Production safe** - No impact on non-notebook code
✅ **Well documented** - Three documentation files + inline comments

## Files Changed

**Modified:**
1. `src/prompt_moo/llm_workers.py` - Added `_allow_subclass_override`
2. `src/prompt_moo/algorithm.py` - Added `_allow_subclass_override`
3. `src/prompt_moo/data_input.py` - Already had it
4. `src/prompt_moo/gradient_computer.py` - Added `_allow_subclass_override`
5. `src/prompt_moo/loss_computer.py` - Added `_allow_subclass_override`
6. `src/prompt_moo/prompt_optimizer.py` - Added `_allow_subclass_override`
7. `src/prompt_moo/prompt_template_utils.py` - Already had it
8. `src/prompt_moo/task_predictor.py` - Added `_allow_subclass_override`
9. `expt/Runner.ipynb` - Added reload and cleanup cells

**Created:**
1. `src/prompt_moo/notebook_utils.py` - Helper utilities
2. `NOTEBOOK_USAGE.md` - Usage guide for notebooks
3. `REGISTRY_FIX.md` - Detailed explanation
4. `REGISTRY_FIX_SUMMARY.md` - This summary

## Next Steps

1. **Restart Jupyter kernel** if you have one running
2. **Run all cells** in `Runner.ipynb` 
3. **Verify no errors** - Should see "✓ Reloaded prompt_moo.XXX" messages
4. **Try re-running Cell 2** - Should work without conflicts!

## Technical Details

### Why `_allow_subclass_override = True` Works

Morphic's Registry checks if a key is already registered before registering a new class. With `_allow_subclass_override = True`, it:
1. Checks if key exists
2. If yes, **replaces** old class with new one
3. If no, registers as usual

This is safe because:
- Only happens during development (notebooks)
- Production code doesn't reload modules
- Each reload creates truly fresh class definitions

### Why Module Reload is Necessary

Even with `_allow_subclass_override`, we need reload because:
1. Registry is **global** across all imports
2. Python's import cache keeps old module objects
3. Reload clears cache and creates fresh modules
4. Fresh modules have fresh Registry state

### Worker Pool Cleanup

Concurry worker pools hold resources (threads, limits, etc.). Without cleanup:
- Threads keep running
- Memory leaks accumulate
- Rate limits stay acquired
- Resources exhausted

`clear_worker_pools()` properly stops all worker threads and releases resources.

## Troubleshooting

### Still seeing Registry errors?

**Try:**
1. Restart Jupyter kernel completely
2. Run all cells in order
3. Check that you're using `reload_prompt_moo_modules()`

### Worker pool errors?

**Try:**
1. Call `clear_worker_pools()` before creating new pools
2. Check that previous pools were stopped
3. Restart kernel as last resort

### Import errors?

**Check:**
1. `sys.path` includes PromptMOO/src directory
2. All dependencies installed (`concurry`, `morphic`, etc.)
3. Environment variables set (`OPENROUTER_API_KEY`)

## Success Criteria ✅

You know the fix works when:
- ✅ Can run all notebook cells without errors
- ✅ Can re-run Cell 2 multiple times without conflicts  
- ✅ See reload messages when running Cell 2
- ✅ LLMWorkerPool creates successfully
- ✅ OPRO algorithm runs without crashes
- ✅ Worker pools cleanup without warnings

## Questions?

See:
- `NOTEBOOK_USAGE.md` - Detailed usage examples
- `REGISTRY_FIX.md` - Technical deep dive
- `src/prompt_moo/notebook_utils.py` - Source code with docstrings

